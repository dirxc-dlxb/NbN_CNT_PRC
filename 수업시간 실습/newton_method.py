"""출처: lecture 4_Simulation1, 9–10쪽. 방정식 3x − cos(x) = 0."""

import matplotlib.pyplot as plt
import numpy as np


def f(x):
    return 3 * x - np.cos(x)


def df(x):
    return 3 + np.sin(x)


def newton_method(x0, f, df):
    # 교안의 코드에서 뉴턴 갱신량에 곱한 0.2를 유지한다.
    return x0 - (f(x0) / df(x0)) * 0.2


if __name__ == "__main__":
    x = np.linspace(0, 1)
    solution = 0.5
    solutions = []
    for index in range(11):
        solution = newton_method(solution, f, df)
        solutions.append(solution)

    plt.stem(
        solutions, np.cos(solutions), linefmt="k--", markerfmt="ko",
        basefmt=" ", label=f"[{index:2d}] Newton method",
    )
    plt.plot(x, 3 * x, label=r"$3x$")
    plt.plot(x, np.cos(x), label=r"$\cos x$")
    plt.xlim(0, 1)
    plt.ylim(0, 2.5)
    plt.grid(True)
    plt.legend()
    plt.savefig("newton_method_1.png", bbox_inches="tight")
    plt.show()
