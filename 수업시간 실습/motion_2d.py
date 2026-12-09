"""출처: lecture 4_Simulation2, 14–17쪽. 공기 저항 유무에 따른 2차원 운동."""

import matplotlib.pyplot as plt
import numpy as np

from Euler_m_function import eulerm

g = 9.801
m = 50 / 1000
cd = 4.3e-4


def f(t, y):
    _, _, vx, vy = y
    speed = np.sqrt(vx**2 + vy**2)
    return np.array([vx, vy, -cd * vx * speed / (2 * m), -g - cd * vy * speed / (2 * m)])


if __name__ == "__main__":
    v0 = 67
    theta = np.deg2rad(9)
    y0 = 10
    initial = [0, y0, v0 * np.cos(theta), v0 * np.sin(theta)]
    t, y = eulerm(f, initial, 0, 2.7, 0.01)

    xp = y[:, 0]
    yp = np.tan(theta) * xp - g * xp**2 / (2 * v0**2 * np.cos(theta)**2) + y0
    plt.plot(y[:, 0], y[:, 1], c="k", label="drag")
    plt.plot(xp, yp, c="k", ls="--", label="no drag")
    plt.grid()
    plt.title("2D trajectory")
    plt.xlabel("range - m")
    plt.ylabel("elevation - m")
    plt.legend()
    plt.show()
