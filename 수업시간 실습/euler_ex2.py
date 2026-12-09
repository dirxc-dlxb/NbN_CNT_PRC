"""출처: lecture 4_Simulation1, 7–8쪽. y' = -0.05y + 2, y(0) = 0."""

import matplotlib.pyplot as plt
import numpy as np

from Euler_function import euler


def f(t, y):
    return -0.05 * y + 2


def fa(t):
    return 40 * (1 - np.exp(-0.05 * t))


if __name__ == "__main__":
    t0, tf, y0, h = 0, 80, 0, 10
    t, y = euler(f, y0, t0, tf, h)
    ta = np.linspace(t0, tf)

    plt.scatter(t, y, c="k", marker="o", label="Euler Method")
    plt.plot(ta, fa(ta), c="k", ls="--", label="True Solution")
    plt.grid()
    plt.title("Comparison of true solution and Euler method")
    plt.xlabel("t")
    plt.ylabel("y")
    plt.legend()
    plt.show()
