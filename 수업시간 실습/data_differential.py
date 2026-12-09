"""출처: lecture 3_Python_app3, 6–8쪽.

기존 미분그래프.py에 빠진 실행 진입점과 차분 계산을 교안에 맞게 복원했다.
"""

import matplotlib.pyplot as plt
import numpy as np

from lecture_data import load_data


def g(x, y):
    new_x = (x[:-1] + x[1:]) / 2
    new_y = np.diff(y) / np.diff(x)
    return new_x, new_y


if __name__ == "__main__":
    x, y = load_data(__file__, "input.csv").T
    fit = np.poly1d(np.polyfit(x, y, 2))
    fit_x = np.linspace(0, 1)
    fit_y = fit(fit_x)

    _, (ax1, ax2) = plt.subplots(2, 1, layout="constrained")
    ax1.set(title="Original function", xlim=(0, 1), ylim=(-2, 2))
    ax1.tick_params(labelbottom=False)
    ax1.plot(fit_x, fit_y, "k--")
    ax1.scatter(x, y)
    ax1.grid(True)

    ax2.set(title="Differential function", xlim=(0, 1), ylim=(-20, 20))
    ax2.plot(fit_x[:-1], np.diff(fit_y) / np.diff(fit_x), "k--")
    new_x, new_y = g(x, y)
    ax2.scatter(new_x, new_y)
    ax2.grid(True)
    plt.show()
