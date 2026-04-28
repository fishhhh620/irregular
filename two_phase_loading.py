"""
两阶段装载：第一阶段用标准矩形容器贪心装载（无轮廓约束），
生成初始放置方案，用作 A3C 的监督信号。
"""
import numpy as np
from item_and_container_irregular import Item


class StandardContainer:
    """
    标准矩形容器，无轮廓约束，用于第一阶段贪心装载。

    与 IrregularContainer 接口对齐：
      get_placeable_actions(item) → [(pos, rot), ...]
      place(item, pos, rot)       → bool
    """

    def __init__(self, L, W, H, support_threshold=0.3):
        self.L = L
        self.W = W
        self.H = H
        self.support_threshold = support_threshold
        self.occupancy = np.zeros((L, W, H), dtype=bool)
        self.items = []
        self.volume_used = 0

    # ------------------------------------------------------------------ #

    def _candidate_points(self):
        """极角点集合：原点 + 已放物品的三个角落延伸点。"""
        pts = {(0, 0, 0)}
        for it in self.items:
            x, y, z = it.position
            l, w, h = it.get_current_dims()
            pts.add((x + l, y, z))
            pts.add((x, y + w, z))
            pts.add((x, y, z + h))
        return pts

    def _is_supported(self, x, y, z, l, w, h):
        if z == 0:
            return True
        support = np.sum(self.occupancy[x:x + l, y:y + w, z - 1])
        return (support / (l * w)) >= self.support_threshold

    def get_placeable_actions(self, item):
        """
        返回可放置的 (position, rotation) 列表，
        按 (z, y, x) 升序排序（先填低层 → 靠里 → 靠左）。
        """
        actions = []
        for rot in range(6):
            item_copy = item.copy()
            item_copy.rotation = rot
            l, w, h = item_copy.get_current_dims()

            for pt in self._candidate_points():
                px, py, pz = pt
                if px + l > self.L or py + w > self.W or pz + h > self.H:
                    continue
                if np.any(self.occupancy[px:px + l, py:py + w, pz:pz + h]):
                    continue
                if not self._is_supported(px, py, pz, l, w, h):
                    continue
                actions.append((pt, rot))

        actions.sort(key=lambda a: (a[0][2], a[0][1], a[0][0]))
        return actions

    def place(self, item, pos, rot):
        """放置物品，返回是否成功。"""
        item_copy = item.copy()
        item_copy.rotation = rot
        l, w, h = item_copy.get_current_dims()
        x, y, z = pos

        if x + l > self.L or y + w > self.W or z + h > self.H:
            return False
        if np.any(self.occupancy[x:x + l, y:y + w, z:z + h]):
            return False
        if not self._is_supported(x, y, z, l, w, h):
            return False

        self.occupancy[x:x + l, y:y + w, z:z + h] = True
        item_copy.position = pos
        self.items.append(item_copy)
        self.volume_used += item_copy.volume
        return True
