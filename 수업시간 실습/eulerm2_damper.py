"""출처: lecture 4_Simulation2, 12–13쪽. 두 용수철과 감쇠기가 연결된 질량."""

import matplotlib.pyplot as plt
import numpy as np

from Euler_m_function import eulerm

m, b, k1, k2 = 10, 5, 1, 1
x1eq, x2eq = 0, 0


def f(t, y):
    v, x = y
    return np.array([(-b * v - k1 * (x - x1eq) - k2 * (x - x2eq)) / m, v])


if __name__ == "__main__":
    t, y = eulerm(f, [0, 1], 0, 20, 0.01)
    plt.plot(t, y[:, 1], c="k", label="displacement [m]")
    plt.plot(t, y[:, 0], c="k", ls="--", label="velocity [m/s]")
    plt.grid()
    plt.title("Eulerm to solve the 2nd order diff eqs")
    plt.xlabel("time [s]")
    plt.ylabel("displacement & velocity")
    plt.legend()
    plt.show()
