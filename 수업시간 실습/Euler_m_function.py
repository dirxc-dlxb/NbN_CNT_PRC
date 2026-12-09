"""출처: lecture 4_Simulation2, 10쪽. 연립 미분방정식용 오일러 방법."""

import numpy as np

from Euler_function import euler


def eulerm(f, y0, t0, tf, h):
    t, y = euler(f, np.asarray(y0, dtype=float), t0, tf, h)
    return np.asarray(t), np.asarray(y)
