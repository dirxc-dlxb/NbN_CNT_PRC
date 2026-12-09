import numpy as np


def trap1(f, a, b, n=100):
    x = np.linspace(a, b, n + 1)
    sm = 0
    integral_values = [0]

    for i in range(n):
        h = x[i + 1] - x[i]
        ar = (f(x[i]) + f(x[i + 1])) / 2 * h

        sm += ar
        integral_values.append(sm)

    return x, np.array(integral_values)


def trap2(f, a, b, n=100):
    x = np.linspace(a, b, n + 1)
    sm = 0

    for i in range(n):
        h = x[i + 1] - x[i]
        ar = (f(x[i]) + f(x[i + 1])) / 2 * h
        sm += ar

    return sm