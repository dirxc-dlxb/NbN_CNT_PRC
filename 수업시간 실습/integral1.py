import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import trapezoid

h = 0.01
min_x = 1
max_x = 5


def f(x):
    return 3 * x ** 2 + 2 * x + 6


def int_f(func, x_min, x_max, h):
    n = int(np.ceil((x_max - x_min) / h))
    x = np.linspace(x_min, x_max, n + 1)

    output = 0

    for idx in range(len(x) - 1):
        dx = x[idx + 1] - x[idx]
        output += (func(x[idx]) + func(x[idx + 1])) * dx / 2

    return output


if __name__ == "__main__":
    x = np.linspace(0, 8, 500)
    x_inf = np.linspace(min_x, max_x, 401)
    y_inf = f(x_inf)

    result_manual = int_f(f, min_x, max_x, h)
    result_scipy = trapezoid(y_inf, x=x_inf)

    print(f"사다리꼴 합: {result_manual:.6f}")
    print(f"SciPy 적분: {result_scipy:.6f}")

    plt.plot(x, f(x))
    plt.fill_between(x_inf, y_inf, color="red", alpha=0.5)

    plt.text(0.1, 55, f"TZ int: {result_manual:.3f}")
    plt.text(0.1, 65, f"SCIPY: {result_scipy:.3f}")

    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.grid(True)
    plt.xlim(0, 8)
    plt.ylim(0, 200)
    plt.show()