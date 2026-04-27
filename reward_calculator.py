"""
奖励计算器
"""
import numpy as np

from item_and_container_irregular import Item, IrregularContainer as ImprovedContainer


class RewardCalculator:
    def __init__(self):
        self.prev_utilization = 0.0
        self.placement_history = []

    def calculate_reward(self, container: ImprovedContainer, item: Item, action_success: bool):
        if not action_success:
            return -5.0

        reward = 0.0

        # 1. 体积利用率增量奖励 (核心奖励，权重提升)
        current_utilization = container.volume_used / container.valid_volume

        utilization_improvement = current_utilization - self.prev_utilization
        reward += 100.0 * utilization_improvement
        self.prev_utilization = current_utilization

        # 2. 紧密性奖励 (权重降低，避免分散优化目标)
        compactness_score = self._calculate_compactness(container, item)
        reward += 1.0 * compactness_score

        support_ratio = self._calculate_support_ratio(container, item)
        if support_ratio < 0.5:
            reward -= 2.0  # 悬空面积超过一半，给予惩罚
        else:
            reward += 1.0 * support_ratio  # 支撑越好越加分

        # 4. 边缘利用奖励 (权重降低)
        edge_bonus = self._calculate_edge_bonus(container, item)
        reward += 0.5 * edge_bonus

        # 5. 稳定性奖励 (权重降低)
        stability_bonus = self._calculate_stability_bonus(container, item)
        reward += 0.5 * stability_bonus

        return reward

    def _calculate_compactness(self, container: ImprovedContainer, item: Item):
        x, y, z = item.position
        l, w, h = item.get_current_dims()

        contact_area = 0
        total_surface = 2 * (l * w + l * h + w * h)

        if z > 0:
            contact_area += np.sum(container.occupancy[x:x + l, y:y + w, z - 1])
        else:
            contact_area += l * w

        if x > 0:
            contact_area += np.sum(container.occupancy[x - 1, y:y + w, z:z + h])
        if y > 0:
            contact_area += np.sum(container.occupancy[x:x + l, y - 1, z:z + h])
        if x + l < container.L:
            contact_area += np.sum(container.occupancy[x + l, y:y + w, z:z + h])
        if y + w < container.W:
            contact_area += np.sum(container.occupancy[x:x + l, y + w, z:z + h])
        if z + h < container.H:
            contact_area += np.sum(container.occupancy[x:x + l, y:y + w, z + h])

        return min(1.0, contact_area / total_surface)

    def _calculate_edge_bonus(self, container: ImprovedContainer, item: Item):
        x, y, z = item.position
        l, w, h = item.get_current_dims()

        edge_score = 0.0
        if x == 0: edge_score += 0.25
        if y == 0: edge_score += 0.25
        if x + l == container.L: edge_score += 0.25
        if y + w == container.W: edge_score += 0.25

        return edge_score

    def _calculate_stability_bonus(self, container: ImprovedContainer, item: Item):
        x, y, z = item.position
        l, w, h = item.get_current_dims()

        if z == 0:
            return 1.0

        support_area = np.sum(container.occupancy[x:x + l, y:y + w, z - 1])
        total_area = l * w
        support_ratio = support_area / total_area

        return support_ratio

    # ====== 新增方法：计算货物底部的支撑面积比例 ======
    def _calculate_support_ratio(self, container: ImprovedContainer, item: Item):
        x, y, z = item.position
        l, w, h = item.get_current_dims()

        if z == 0:
            return 1.0  # 放在集装器最底层，视为100%支撑

        # 检查正下方一层 (z-1) 的体素占用情况
        support_area = np.sum(container.occupancy[x:x + l, y:y + w, z - 1])
        total_bottom_area = l * w

        return support_area / total_bottom_area
