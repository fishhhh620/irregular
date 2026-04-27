"""
装载分析工具 - 独立运行版
用法：把此文件放到你的代码目录下，直接运行：
    python analyze_loading.py

功能：
  分析件数多但装载率低的原因：
  - 每件货物是否装入、装在哪里
  - 未装货物的原因（无位置 / 支撑不足 / 轮廓约束）
  - 剩余碎片空间分布
  - 空间账本诊断

如需分析Excel真实数据，在最底部 if __name__ == '__main__' 里
取消注释 run_from_excel(...) 并填写路径即可。
"""

import sys
import os
import numpy as np

# ── 把此文件放到你的代码目录后，无需修改路径 ──────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from item_and_container_irregular import Item, IrregularContainer
from parameter_irregular import (
    CONTAINER_TYPE,
    IRREGULAR_CONTAINER_CONFIGS,
)


# ======================================================================
# 工具函数
# ======================================================================

def _depth_score(entry):
    """最深处启发式得分：越靠近原点越优先"""
    x, y, z = entry[0]
    return x + y + z * 2


def analyze_episode(items_data, container_type=None, episode_label=""):
    """
    模拟贪心装载一组货物，输出详细分析报告。

    参数
    ----
    items_data     : [(l, w, h), ...]
    container_type : 集装器类型字符串，None 则使用 parameter 里的默认值
    episode_label  : 打印时的标识（如 episode id）
    """
    ctype = container_type or CONTAINER_TYPE
    cfg   = IRREGULAR_CONTAINER_CONFIGS[ctype]
    L, W, H      = cfg['size']
    valid_volume = cfg['valid_volume']

    container = IrregularContainer(ctype)

    placed   = []  # (idx, item, position, rotation)
    rejected = []  # (idx, dims, reason)

    # ── 逐件尝试装载 ────────────────────────────────────────────────
    for idx, dims in enumerate(items_data):
        l, w, h = dims
        item = Item(l, w, h)

        valid_actions = container.get_placeable_point_actions(item)

        if not valid_actions:
            rejected.append((idx, dims, "无合法放置位置"))
            continue

        # 最深处启发式：选 x+y+z 最小的候选位置
        best     = min(valid_actions, key=_depth_score)
        position = best[0]
        rotation = best[1]

        success = container.try_place_item(item, position, rotation)
        if success:
            placed.append((idx, item, position, rotation))
        else:
            rejected.append((idx, dims, "try_place_item失败"))

    # ── 统计 ─────────────────────────────────────────────────────────
    util             = container.volume_used / valid_volume
    total_item_vol   = sum(l * w * h for l, w, h in items_data)
    placed_item_vol  = sum(it.volume for _, it, _, _ in placed)
    cand_vols        = [b.x * b.y * b.z for b in container.candidates]

    sep = "=" * 62

    print(f"\n{sep}")
    title = f"装载分析报告"
    if episode_label:
        title += f"  [{episode_label}]"
    print(f"  {title}")
    print(f"  集装器: {ctype}  ({L}×{W}×{H})  合法体积={valid_volume}")
    print(sep)

    # ── 1. 总览 ──────────────────────────────────────────────────────
    print(f"\n▶ 总览")
    print(f"  货物总件数     : {len(items_data)}")
    print(f"  装入件数       : {len(placed)}  ({len(placed)/max(len(items_data),1):.1%})")
    print(f"  未装件数       : {len(rejected)}")
    print(f"  货物总体积     : {total_item_vol}")
    print(f"  理论最大装载率 : {min(1.0, total_item_vol/valid_volume):.2%}"
          f"  (货物总体积/合法体积)")
    print(f"  实际装载率     : {util:.2%}")
    print(f"  体积损失       : {total_item_vol - placed_item_vol}"
          f"  (未装货物体积之和)")

    # ── 2. 装入货物明细（前30件）────────────────────────────────────
    print(f"\n▶ 装入货物明细（前30件）")
    print(f"  {'序号':>4}  {'尺寸':>10}  {'体积':>4}  {'位置(x,y,z)':>16}  旋转")
    for i, (idx, item, pos, rot) in enumerate(placed[:30]):
        l0, w0, h0 = item.dims
        print(f"  {idx:>4}  {l0}×{w0}×{h0:>2}  ({item.volume:>4})  "
              f"  {str(pos):>16}  rot={rot}")
    if len(placed) > 30:
        print(f"  ... 共 {len(placed)} 件，仅显示前30件")

    # ── 3. 未装货物明细 ──────────────────────────────────────────────
    print(f"\n▶ 未装货物明细（共 {len(rejected)} 件）")
    if rejected:
        reason_cnt = {}
        for _, _, reason in rejected:
            reason_cnt[reason] = reason_cnt.get(reason, 0) + 1
        for reason, cnt in reason_cnt.items():
            print(f"  {reason} : {cnt} 件")

        rej_vols = [l * w * h for _, (l, w, h), _ in rejected]
        print(f"\n  未装货物体积分布:")
        print(f"    最小 {min(rej_vols)}  最大 {max(rej_vols)}"
              f"  均值 {np.mean(rej_vols):.1f}  中位 {np.median(rej_vols):.1f}")

        print(f"\n  未装货物尺寸列表（前20件）:")
        for idx, (l, w, h), reason in rejected[:20]:
            print(f"    [{idx:>3}] {l}×{w}×{h}  体积={l*w*h}  原因={reason}")
        if len(rejected) > 20:
            print(f"    ... 共 {len(rejected)} 件")
    else:
        print(f"  全部货物均已装入")

    # ── 4. 碎片空间分析 ──────────────────────────────────────────────
    print(f"\n▶ 剩余候选空间分析")
    if cand_vols:
        print(f"  候选空间数量  : {len(cand_vols)}")
        print(f"  体积 最大={max(cand_vols)}  最小={min(cand_vols)}"
              f"  总和={sum(cand_vols)}")
        print(f"  体积 <  4 的碎片: {sum(1 for v in cand_vols if v < 4)} 个")
        print(f"  体积 <  8 的碎片: {sum(1 for v in cand_vols if v < 8)} 个")
        print(f"  体积 < 27 的碎片: {sum(1 for v in cand_vols if v < 27)} 个")

        top5 = sorted(container.candidates,
                      key=lambda b: b.x * b.y * b.z, reverse=True)[:5]
        print(f"\n  最大的5个候选空间:")
        for b in top5:
            vol = b.x * b.y * b.z
            in_mask = np.all(container.contour_mask[
                b.lx:b.lx+b.x, b.ly:b.ly+b.y, b.lz:b.lz+b.z
            ]) if (b.lx+b.x <= L and b.ly+b.y <= W and b.lz+b.z <= H) else False
            print(f"    位置({b.lx:>2},{b.ly:>2},{b.lz:>2})"
                  f"  尺寸 {b.x}×{b.y}×{b.z}"
                  f"  体积={vol:>5}"
                  f"  {'合法' if in_mask else '含禁区'}")
    else:
        print(f"  无候选空间")

    # ── 5. 空间账本 ──────────────────────────────────────────────────
    candidate_total  = sum(cand_vols)
    unreachable      = valid_volume - container.volume_used - candidate_total

    print(f"\n▶ 空间账本")
    print(f"  合法总体积                  = {valid_volume:>6}")
    print(f"  已装载体积                  = {container.volume_used:>6}"
          f"  ({container.volume_used/valid_volume:.1%})")
    print(f"  候选空间体积之和            = {candidate_total:>6}"
          f"  ({candidate_total/valid_volume:.1%})")
    print(f"  不可达体积（碎片+空间误差） = {unreachable:>6}"
          f"  ({max(0,unreachable)/valid_volume:.1%})")

    # ── 6. 根因诊断 ──────────────────────────────────────────────────
    print(f"\n▶ 根因诊断")

    item_rate  = len(placed) / max(len(items_data), 1)
    avg_placed = np.mean([it.volume for _, it, _, _ in placed]) if placed else 0
    avg_all    = np.mean([l*w*h for l,w,h in items_data]) if items_data else 0

    if util >= 0.80:
        print(f"  ✅ 装载率良好（{util:.1%}），无明显问题")

    elif item_rate >= 0.80 and util < 0.70:
        print(f"  ❌ 件数装载率高({item_rate:.0%})但体积装载率低({util:.0%})")
        print(f"     货物平均体积={avg_all:.1f}，货物偏小，间隙积累导致碎片多")
        print(f"     建议：提升紧密性奖励权重，或在放置规则里优先选更深位置")

    elif len(rejected) > 0:
        rej_vols  = [l*w*h for _, (l,w,h), _ in rejected]
        max_cand  = max(cand_vols) if cand_vols else 0
        if min(rej_vols) > max_cand:
            print(f"  ❌ 碎片化：最小未装货物({min(rej_vols)}) > 最大剩余空间({max_cand})")
            print(f"     货物无法放入任何剩余空间，属于正常的空间碎片问题")
            print(f"     建议：调整货物放置顺序（大件先放），减少碎片")
        else:
            print(f"  ⚠️  仍有可容纳货物的空间，但支撑/轮廓约束阻止了装载")
            print(f"     建议：适当放宽支撑条件（当前阈值可能过严）")

    if unreachable > valid_volume * 0.15:
        print(f"  ⚠️  不可达体积占比 {unreachable/valid_volume:.0%}，空间碎片化严重")
        print(f"     考虑改进MetaBox空间分割逻辑，减少无效候选空间")

    print(f"\n{sep}\n")
    return container, placed, rejected


# ======================================================================
# 从Excel读取真实数据
# ======================================================================

def run_from_excel(excel_file, episode_id, data_scale=4000,
                   container_type=None, sheet_name=None):
    """
    从Excel读取指定episode的货物数据并分析。

    参数
    ----
    excel_file     : Excel文件路径，如 "数据_AKE_irregular.xlsx"
    episode_id     : 要分析的episode编号（数据集编号列的值）
    data_scale     : 工作表规模，默认4000（即"规模4000"这张表）
    container_type : 集装器类型，None则用parameter里的默认值
    sheet_name     : 直接指定工作表名称，指定后忽略data_scale
    """
    import pandas as pd

    sname = sheet_name or f"规模{data_scale}"
    print(f"读取文件: {excel_file}  工作表: {sname}  Episode: {episode_id}")

    try:
        df   = pd.read_excel(excel_file, sheet_name=sname)
        data = np.array(df)
    except Exception as e:
        print(f"读取失败: {e}")
        return

    mask    = data[:, 0] == episode_id
    ep_data = data[mask]

    if len(ep_data) == 0:
        print(f"Episode {episode_id} 不存在，可用编号: {np.unique(data[:, 0])[:10]}")
        return

    items_data = [(int(r[2]), int(r[3]), int(r[4])) for r in ep_data]
    print(f"读取成功，共 {len(items_data)} 件货物")

    analyze_episode(items_data,
                    container_type=container_type,
                    episode_label=f"Episode {episode_id}")


def run_multiple_episodes(excel_file, episode_ids, data_scale=4000,
                          container_type=None):
    """批量分析多个episode，输出汇总对比"""
    import pandas as pd

    sname = f"规模{data_scale}"
    try:
        df   = pd.read_excel(excel_file, sheet_name=sname)
        data = np.array(df)
    except Exception as e:
        print(f"读取失败: {e}")
        return

    results = []
    for eid in episode_ids:
        mask    = data[:, 0] == eid
        ep_data = data[mask]
        if len(ep_data) == 0:
            continue
        items_data = [(int(r[2]), int(r[3]), int(r[4])) for r in ep_data]
        ctype      = container_type or CONTAINER_TYPE
        cfg        = IRREGULAR_CONTAINER_CONFIGS[ctype]
        valid_vol  = cfg['valid_volume']

        container  = IrregularContainer(ctype)
        placed_cnt = 0
        for dims in items_data:
            item = Item(*dims)
            acts = container.get_valid_positions(item)
            if not acts:
                continue
            best = min(acts, key=_depth_score)
            if container.try_place_item(item, best[0], best[1]):
                placed_cnt += 1

        util = container.volume_used / valid_vol
        results.append((eid, len(items_data), placed_cnt, util))

    print(f"\n{'='*55}")
    print(f"  批量分析汇总  ({len(results)} 个 episodes)")
    print(f"{'='*55}")
    print(f"  {'EpID':>6}  {'总件':>5}  {'装入':>5}  {'件数率':>7}  {'装载率':>7}")
    for eid, total, placed, util in results:
        print(f"  {eid:>6}  {total:>5}  {placed:>5}  "
              f"{placed/max(total,1):>7.1%}  {util:>7.2%}")
    utils = [r[3] for r in results]
    print(f"{'─'*55}")
    print(f"  平均装载率: {np.mean(utils):.2%}  "
          f"最高: {max(utils):.2%}  最低: {min(utils):.2%}")
    print(f"{'='*55}\n")


# ======================================================================
# 入口：修改这里来分析你的数据
# ======================================================================

if __name__ == '__main__':

    # ── 选项1：分析单个Excel episode ─────────────────────────────────
    # 取消下面两行的注释，填入你的文件路径和episode编号
    #
    EXCEL = "数据_AKE_irregular.xlsx"   # 改成你的文件名
    run_from_excel(EXCEL, episode_id=1, data_scale=4000)

    # ── 选项2：批量分析多个episode ───────────────────────────────────
    # 取消下面两行的注释
    #
    # EXCEL = "数据_AKE_irregular.xlsx"
    # run_multiple_episodes(EXCEL, episode_ids=list(range(1, 11)), data_scale=4000)

    # ── 选项3：内置测试数据（无需Excel，验证分析逻辑）────────────────
    print("使用内置测试数据（无需Excel文件）")
    print("如需分析真实数据，请编辑此文件底部，取消注释选项1或选项2\n")

    # 场景A：小件为主（复现你遇到的"件数多但利用率低"问题）
    small_items = (
        [(2, 2, 2)] * 15 +
        [(2, 3, 2)] * 10 +
        [(3, 2, 2)] * 8  +
        [(2, 2, 3)] * 7
    )
    analyze_episode(small_items, episode_label="场景A：小件为主")

    # 场景B：大小混合（对比用）
    mixed_items = (
        [(5, 4, 4)] * 3 +
        [(4, 4, 3)] * 5 +
        [(3, 3, 3)] * 6 +
        [(2, 3, 2)] * 8 +
        [(2, 2, 2)] * 8
    )
    analyze_episode(mixed_items, episode_label="场景B：大小混合")
    # 对比：原始顺序 vs 大件优先
    EXCEL = "数据_AKE_irregular.xlsx"

    import pandas as pd
    df   = pd.read_excel(EXCEL, sheet_name="规模4000")
    data = np.array(df)
    mask = data[:, 0] == 1
    ep   = data[mask]
    items_original = [(int(r[2]),int(r[3]),int(r[4])) for r in ep]
    items_sorted   = sorted(items_original,
                        key=lambda x: x[0]*x[1]*x[2], reverse=True)

    print("── 原始顺序 ──")
    analyze_episode(items_original, episode_label="原始顺序")

    print("── 大件优先 ──")
    analyze_episode(items_sorted, episode_label="大件优先")