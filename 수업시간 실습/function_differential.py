"""출처: lecture 3_Python_app3, 3–4쪽. 전진 차분으로 함수 미분하기."""

import matplotlib.pyplot as plt
import numpy as np


def f(x):
    return 3 * x**2 + 2 * x + 6


def g(func, x):
    h = 0.01
    return (func(x + h) - func(x)) / h


if __name__ == "__main__":
    x = np.linspace(0, 10)
    fig, (ax1, ax2) = plt.subplots(2, 1, layout="constrained")
    ax1.set(title="Original function", xlim=(0, 10), ylim=(0, 400))
    ax1.tick_params(labelbottom=False)
    ax1.plot(x, f(x))
    ax1.grid(True)
    ax2.set(title="Differential function", xlim=(0, 10), ylim=(0, 200))
    ax2.plot(x, g(f, x))
    ax2.grid(True)

    x = np.linspace(0, 10 * np.pi, 500)
    plt.figure()
    plt.plot(x, np.sin(x), "k--", label="sin(x)")
    plt.plot(x, g(np.sin, x), "r-", label="Derivative of sin(x)")
    plt.grid(True)
    plt.legend()
    plt.show()
