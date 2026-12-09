"""출처: lecture 4_Simulation2, 10–11쪽. 비선형 연립 미분방정식."""

import matplotlib.pyplot as plt
import numpy as np

from Euler_m_function import eulerm


def f(t, y):
    x1, x2 = y
    return np.array([
        -2 * x1**2 + 2 * x1 + x2 - 1,
        -x1 - 3 * x2**2 + 2 * x2 + 2,
    ])


if __name__ == "__main__":
    t, y = eulerm(f, [2.0, 0.0], 0, 2, 0.01)
    plt.plot(t, y[:, 0], c="k", label="x1")
    plt.plot(t, y[:, 1], c="k", ls="--", label="x2")
    plt.grid()
    plt.title("Modified Euler method to solve multi diff eqs")
    plt.xlabel("t")
    plt.ylabel("x1 and x2")
    plt.legend()
    plt.show()
