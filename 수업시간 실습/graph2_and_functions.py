"""출처: lecture 3_Python_app1_add, 13–14쪽."""

import matplotlib.pyplot as plt
import numpy as np


def func(x):
    return np.sin(x)


if __name__ == "__main__":
    x = np.linspace(0, 3 * np.pi)
    plt.figure()
    plt.plot(x, func(x))
    plt.grid(True)

    x = np.linspace(0, 10)
    plt.figure()
    plt.plot(x, 3 * x + 2)
    plt.grid(True)

    # 14쪽의 왼쪽에 제시된 함수와 범위도 그린다. ln(0)은 정의되지 않는다.
    fig, axes = plt.subplots(2, 2, layout="constrained")
    curves = (
        (np.cos, -np.pi, 2 * np.pi, "cos(x)"),
        (lambda x: 3 * x + 2, 0, 5, "3x + 2"),
        (np.log, 0, 10, "ln(x)"),
        (np.exp, -5, 5, "exp(x)"),
    )
    for ax, (function, start, stop, label) in zip(axes.flat, curves):
        x = np.linspace(start, stop, 201)
        if function is np.log:
            x = x[1:]
        ax.plot(x, function(x))
        ax.set_title(label)
        ax.grid(True)
    plt.show()
