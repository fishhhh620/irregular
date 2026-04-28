"""
批量测试所有监督比例模型
- 数据集: EXCEL_FILE（由 parameter_irregular.py 确定）
- 模型: SAVE_DIR/ratio_XXXpct/model.pth（0%~100%）
- 输出: 测试总时间、平均每案例用时、空间利用率、平均每箱装载货物数
- 每个比例生成 3D 装载图（最高利用率的 episode）
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import torch
import time
import numpy as np

from parameter_irregular import (
    CONTAINER_SIZE, CONTAINER_TYPE, SAVE_DIR, EXCEL_FILE,
    DATA_SCALE, LOOKAHEAD_K, K_MAX, IRREGULAR_CONTAINER_CONFIGS,
)
from network_irregular import IrregularA3CNet as ImprovedA3CNet
from data_loader import load_excel_data, extract_episode_data_corrected, OnlineItemIterator
from environment_irregular import IrregularBinPackingEnv


RATIOS = [round(i / 10, 1) for i in range(11)]  # 0.0, 0.1, ..., 1.0


# ======================================================================
#  核心：单 episode 贪心推理
# ======================================================================

def _run_episode(net, excel_data, episode_id):
    """
    用已加载的模型贪心推理一个 episode。
    返回: (placed, total, utilization, container)
    """
    L, W, H = CONTAINER_SIZE

    items_data, _, _ = extract_episode_data_corrected(excel_data, episode_id)
    if not items_data:
        return 0, 0, 0.0, None

    item_iterator = OnlineItemIterator(items_data, [], [])
    env = IrregularBinPackingEnv(CONTAINER_TYPE, [])
    env.reset()

    placed = 0
    total  = len(items_data)

    while item_iterator.has_next():
        result = item_iterator.get_next_item()
        if result is None:
            break
        item_data, _, _ = result

        k   = max(1, min(LOOKAHEAD_K, K_MAX))
        lah = item_iterator.peek_next_items(max(0, k - 1))
        state = env.add_item(item_data, lah)
        if state is None:
            continue

        valid_actions = env.get_valid_actions()
        if not valid_actions:
            continue

        s_tensor = {
            'occupancy_multiscale': {
                'quarter': torch.FloatTensor(
                    state['occupancy_multiscale']['quarter']).unsqueeze(0)
            },
            'candidates':      torch.FloatTensor(state['candidates']).unsqueeze(0),
            'current_item':    torch.FloatTensor(state['current_item']).unsqueeze(0),
            'remaining_items': torch.FloatTensor(state['remaining_items']).unsqueeze(0),
            'global_features': torch.FloatTensor(state['global_features']).unsqueeze(0),
            'height_map':      torch.FloatTensor(state['height_map']).unsqueeze(0),
            'lookahead_items': torch.FloatTensor(state['lookahead_items']).unsqueeze(0),
        }

        feats = []
        for entry in valid_actions:
            pos, rot = entry[0], entry[1]
            x, y, z  = pos
            bx, by, bz = entry[2] if len(entry) > 2 else (1, 1, 1)
            feats.append([
                x  / max(L - 1, 1),
                y  / max(W - 1, 1),
                z  / max(H - 1, 1),
                rot / 5.0,
                bx / L,
                by / W,
                bz / H,
                (bx * by * bz) / (L * W * H),
            ])
        action_feats = torch.FloatTensor(feats)

        with torch.no_grad():
            fused  = net.encode_state(s_tensor)
            scores = net.score_actions(fused, action_feats)

        best_action = valid_actions[scores.argmax().item()]
        env.step((best_action[0], best_action[1]))
        if env.current_item is None:
            placed += 1

    util = env.container.volume_used / env.container.valid_volume
    return placed, total, util, env.container


# ======================================================================
#  单比例测试
# ======================================================================

def test_one_ratio(ratio, excel_data, unique_episodes):
    ratio_pct  = int(round(ratio * 100))
    ratio_dir  = os.path.join(SAVE_DIR, f'ratio_{ratio_pct:03d}pct')
    model_path = os.path.join(ratio_dir, 'model.pth')

    if not os.path.exists(model_path):
        print(f"  [跳过] 模型文件不存在: {model_path}")
        return None

    sep = "=" * 60
    print(f"\n{sep}")
    print(f"  测试模型  [监督比例 = {ratio_pct}%]  {model_path}")
    print(sep)

    try:
        net = ImprovedA3CNet(CONTAINER_SIZE)
        net.load_state_dict(torch.load(model_path, map_location='cpu'))
        net.eval()
    except Exception as e:
        print(f"  [错误] 加载模型失败: {e}")
        return None

    t_start = time.time()

    total_placed   = 0
    total_items    = 0
    total_util     = 0.0
    n_episodes     = 0
    best_container = None
    best_util      = -1.0

    for ep_id in unique_episodes:
        try:
            placed, total, util, container = _run_episode(net, excel_data, ep_id)
        except Exception as e:
            print(f"  [警告] Episode {ep_id} 出错: {e}")
            continue

        total_placed += placed
        total_items  += total
        total_util   += util
        n_episodes   += 1

        if util > best_util:
            best_util      = util
            best_container = container

    t_end     = time.time()
    total_sec = t_end - t_start

    if n_episodes == 0:
        print(f"  [警告] 无有效测试结果")
        return None

    stats = {
        'ratio_pct':         ratio_pct,
        'ratio_dir':         ratio_dir,
        'total_sec':         total_sec,
        'n_episodes':        n_episodes,
        'avg_sec_per_case':  total_sec / n_episodes,
        'avg_utilization':   total_util / n_episodes,
        'avg_items_per_box': total_placed / n_episodes,
        'total_placed':      total_placed,
        'total_items':       total_items,
        'best_container':    best_container,
        'best_util':         best_util,
    }
    return stats


# ======================================================================
#  输出工具
# ======================================================================

def _print_stats(s):
    h   = int(s['total_sec']) // 3600
    m   = (int(s['total_sec']) % 3600) // 60
    sec = int(s['total_sec']) % 60
    sep = "=" * 60
    print(f"\n{sep}")
    print(f"  测试结果  [监督比例 = {s['ratio_pct']}%]")
    print(sep)
    print(f"  测试总时间            : {h}h {m}m {sec}s  ({s['total_sec']:.2f}s)")
    print(f"  平均每案例测试时间    : {s['avg_sec_per_case']:.3f} 秒/案例")
    print(f"  空间利用率(有效体积)  : {s['avg_utilization'] * 100:.2f}%")
    print(f"  平均每箱装载货物数    : {s['avg_items_per_box']:.2f} 个")
    print(f"  测试案例数            : {s['n_episodes']} 个")
    print(f"  成功放置/总物品       : {s['total_placed']}/{s['total_items']}")
    print(sep)


def _save_ratio_result(stats):
    ratio_dir = stats['ratio_dir']
    os.makedirs(ratio_dir, exist_ok=True)
    h   = int(stats['total_sec']) // 3600
    m   = (int(stats['total_sec']) % 3600) // 60
    sec = int(stats['total_sec']) % 60
    lines = [
        "=" * 60,
        f"监督比例 {stats['ratio_pct']}%  测试结果",
        f"生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"数据集  : {EXCEL_FILE}",
        f"集装器  : {CONTAINER_TYPE}",
        "=" * 60,
        f"  测试总时间            : {h}h {m}m {sec}s  ({stats['total_sec']:.2f}s)",
        f"  平均每案例测试时间    : {stats['avg_sec_per_case']:.3f} 秒/案例",
        f"  空间利用率(有效体积)  : {stats['avg_utilization'] * 100:.2f}%",
        f"  平均每箱装载货物数    : {stats['avg_items_per_box']:.2f} 个",
        f"  测试案例数            : {stats['n_episodes']} 个",
        f"  成功放置/总物品       : {stats['total_placed']}/{stats['total_items']}",
        "=" * 60,
    ]
    path = os.path.join(ratio_dir, 'test_result.txt')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f"  [已保存] {path}")


def _save_loading_diagram(container, ratio_pct, ratio_dir):
    """3D 装载图，与 train.py 保持一致。"""
    if container is None or not container.items:
        print(f"  [装载图] 无已放置货物，跳过")
        return

    L, W, H   = container.L, container.W, container.H
    num_items = len(container.items)

    fig = plt.figure(figsize=(14, 9))
    ax  = fig.add_subplot(111, projection='3d')

    try:
        cmap = plt.colormaps['tab20']
    except (AttributeError, KeyError):
        cmap = plt.cm.get_cmap('tab20')
    colors = [cmap(i % 20) for i in range(num_items)]

    for idx, item in enumerate(container.items):
        if item.position is None:
            continue
        x, y, z = item.position
        l, w, h = item.get_current_dims()
        verts = np.array([
            [x,   y,   z],   [x+l, y,   z],   [x+l, y+w, z],   [x,   y+w, z],
            [x,   y,   z+h], [x+l, y,   z+h], [x+l, y+w, z+h], [x,   y+w, z+h],
        ])
        faces = [
            [verts[0], verts[1], verts[2], verts[3]],
            [verts[4], verts[5], verts[6], verts[7]],
            [verts[0], verts[1], verts[5], verts[4]],
            [verts[2], verts[3], verts[7], verts[6]],
            [verts[0], verts[3], verts[7], verts[4]],
            [verts[1], verts[2], verts[6], verts[5]],
        ]
        ax.add_collection3d(Poly3DCollection(
            faces, alpha=0.75, facecolor=colors[idx],
            edgecolor='k', linewidths=0.3))

    # 外边界框
    cv = np.array([[0,0,0],[L,0,0],[L,W,0],[0,W,0],
                   [0,0,H],[L,0,H],[L,W,H],[0,W,H]])
    for e in ([0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],
              [0,4],[1,5],[2,6],[3,7]):
        ax.plot3D(*cv[e].T, color='dimgray', linewidth=1.2,
                  linestyle='--', alpha=0.5)

    # 不规则轮廓约束（分层边界线，蓝色）
    cfg = IRREGULAR_CONTAINER_CONFIGS[container.container_type]
    for (z_start, z_end, y_min, y_max) in cfg['layers']:
        for zz in (z_start, z_end):
            ax.plot([0, L, L, 0, 0],
                    [y_min, y_min, y_max, y_max, y_min],
                    [zz] * 5,
                    color='steelblue', linewidth=1.2, alpha=0.7)

    util = container.volume_used / container.valid_volume
    ax.set_xlim(0, L); ax.set_ylim(0, W); ax.set_zlim(0, H)
    ax.set_xlabel('X（长）'); ax.set_ylabel('Y（宽）'); ax.set_zlabel('Z（高）')
    ax.set_title(
        f'装载图  监督比例 {ratio_pct}%  ·  利用率 {util:.2%}  ·  已装 {num_items} 件',
        fontsize=12, fontweight='bold')
    ax.view_init(elev=25, azim=45)
    plt.tight_layout()

    path = os.path.join(ratio_dir, 'loading_diagram.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  装载图   → {path}")


def _save_summary(all_stats):
    valid = [s for s in all_stats if s is not None]
    if not valid:
        return

    sep     = "=" * 75
    header  = (f"{'比例':>6} | {'利用率':>8} | {'平均货物数':>10} | "
               f"{'平均用时(s/案例)':>16} | {'案例数':>6}")
    divider = "-" * 75

    print(f"\n\n{sep}")
    print("  全比例测试对比汇总")
    print(sep)
    print(header)
    print(divider)
    for s in valid:
        print(f"  {s['ratio_pct']:>3}%  | "
              f"{s['avg_utilization']*100:>7.2f}% | "
              f"{s['avg_items_per_box']:>10.2f} | "
              f"{s['avg_sec_per_case']:>16.3f} | "
              f"{s['n_episodes']:>6}")
    print(sep)

    best = max(valid, key=lambda s: s['avg_utilization'])
    print(f"\n  最优监督比例 → {best['ratio_pct']}%  "
          f"（利用率 {best['avg_utilization']*100:.2f}%）")

    # 汇总文本文件
    summary_path = os.path.join(SAVE_DIR, 'test_all_ratios_summary.txt')
    lines = [
        "全监督比例模型测试汇总报告",
        f"生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"数据集  : {EXCEL_FILE}",
        f"集装器  : {CONTAINER_TYPE}",
        "",
        header,
        divider,
    ]
    for s in valid:
        lines.append(
            f"  {s['ratio_pct']:>3}%  | "
            f"{s['avg_utilization']*100:>7.2f}% | "
            f"{s['avg_items_per_box']:>10.2f} | "
            f"{s['avg_sec_per_case']:>16.3f} | "
            f"{s['n_episodes']:>6}"
        )
    lines += [
        sep,
        f"最优监督比例 → {best['ratio_pct']}%  （利用率 {best['avg_utilization']*100:.2f}%）",
    ]
    os.makedirs(SAVE_DIR, exist_ok=True)
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f"  汇总文件 → {summary_path}")

    # 对比折线图
    ratios = [s['ratio_pct']         for s in valid]
    utils  = [s['avg_utilization'] * 100 for s in valid]
    items  = [s['avg_items_per_box'] for s in valid]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle('各监督比例测试结果对比', fontsize=13)

    ax1.plot(ratios, utils, 'o-', color='steelblue')
    ax1.set_xlabel('监督比例 (%)'); ax1.set_ylabel('平均利用率 (%)')
    ax1.set_title('利用率 vs 监督比例'); ax1.grid(True)
    for r, u in zip(ratios, utils):
        ax1.annotate(f'{u:.1f}%', (r, u),
                     textcoords='offset points', xytext=(0, 6), fontsize=8)

    ax2.plot(ratios, items, 'o-', color='darkorange')
    ax2.set_xlabel('监督比例 (%)'); ax2.set_ylabel('平均装载货物数')
    ax2.set_title('装载货物数 vs 监督比例'); ax2.grid(True)
    for r, it in zip(ratios, items):
        ax2.annotate(f'{it:.1f}', (r, it),
                     textcoords='offset points', xytext=(0, 6), fontsize=8)

    plt.tight_layout()
    cmp_path = os.path.join(SAVE_DIR, 'test_ratio_comparison.png')
    plt.savefig(cmp_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  对比图表 → {cmp_path}")


# ======================================================================
#  入口
# ======================================================================

if __name__ == '__main__':
    sep = "=" * 60
    print(sep)
    print("全监督比例模型测试")
    print(f"  数据集  : {EXCEL_FILE}")
    print(f"  集装器  : {CONTAINER_TYPE}")
    print(f"  模型目录: {SAVE_DIR}")
    print(sep)

    try:
        excel_data = load_excel_data(EXCEL_FILE, DATA_SCALE)
    except Exception as e:
        print(f"读取数据集失败: {e}")
        exit(1)

    unique_episodes = np.unique(excel_data[:, 0])
    print(f"共 {len(unique_episodes)} 个 episode")

    all_stats = []
    for ratio in RATIOS:
        stats = test_one_ratio(ratio, excel_data, unique_episodes)
        all_stats.append(stats)
        if stats is not None:
            _print_stats(stats)
            _save_ratio_result(stats)
            _save_loading_diagram(
                stats['best_container'], stats['ratio_pct'], stats['ratio_dir'])

    _save_summary(all_stats)
