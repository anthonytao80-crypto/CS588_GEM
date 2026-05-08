#!/usr/bin/env python3

import numpy as np
from collections import deque
from typing import List, Tuple, Optional

class Line():
    def __init__(self, n: int):
        """
        n 是滑动平均窗口的大小
        """
        self.n = n
        self.detected = False

        # 多项式系数: x = A*y^2 + B*y + C
        # 使用 deque(maxlen=n) 自动管理队列长度，效率远高于 list.pop(0)
        self.A = deque(maxlen=n)
        self.B = deque(maxlen=n)
        self.C = deque(maxlen=n)

        # 缓存平滑后的系数平均值
        self.A_avg = 0.0
        self.B_avg = 0.0
        self.C_avg = 0.0

    def get_fit(self) -> Optional[Tuple[float, float, float]]:
        """
        返回当前的平滑拟合系数
        """
        if not self.A:
            return None
        return (self.A_avg, self.B_avg, self.C_avg)

    def add_fit(self, fit_coeffs: Optional[List[float]]) -> Optional[Tuple[float, float, float]]:
        """
        获取最新的拟合系数并更新内部平滑系数
        :param fit_coeffs: 包含 3 个元素的 2 次多项式系数列表 [A, B, C]
        """
        # [关键修改] 鲁棒性检查：如果检测失败或输入非法，不更新队列
        if fit_coeffs is None or len(fit_coeffs) < 3:
            self.detected = False
            return self.get_fit()

        self.detected = True

        # 自动入队，如果超过 maxlen，最旧的元素会自动弹出
        self.A.append(fit_coeffs[0])
        self.B.append(fit_coeffs[1])
        self.C.append(fit_coeffs[2])

        # 计算系数的简单算术平均值
        self.A_avg = float(np.mean(self.A))
        self.B_avg = float(np.mean(self.B))
        self.C_avg = float(np.mean(self.C))

        return (self.A_avg, self.B_avg, self.C_avg)

    def reset(self):
        """
        重置平滑记录（通常在目标丢失过久或场景切换时调用）
        """
        self.A.clear()
        self.B.clear()
        self.C.clear()
        self.A_avg = 0.0
        self.B_avg = 0.0
        self.C_avg = 0.0
        self.detected = False
