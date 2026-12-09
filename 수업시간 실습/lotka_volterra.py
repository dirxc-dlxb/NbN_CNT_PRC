import numpy as np
import matplotlib.pyplot as plt

a = 3
b = 2
c = 1
d = 2


def lveq(t, y):
    prey = y[0]
    predator = y[1]

    dydt0 = a * prey - b * prey * predator
    dydt1 = -c * predator + d * prey * predator

    return np.array([dydt0, dydt1])


def RK4(f, h, t0, tmax, y0):
    n = int(np.ceil((tmax - t0) / h))
    tsol = t0 + np.arange(n + 1) * h
    tsol[-1] = tmax

    y = np.asarray(y0, dtype=float)
    ysol = np.zeros((n + 1, len(y)))
    ysol[0] = y

    for i in range(n):
        t = tsol[i]
        dt = tsol[i + 1] - t

        k1 = f(t, y)
        k2 = f(t + dt / 2, y + dt * k1 / 2)
        k3 = f(t + dt / 2, y + dt * k2 / 2)
        k4 = f(t + dt, y + dt * k3)

        y = y + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        ysol[i + 1] = y

    return tsol, ysol


h = 0.01
t0 = 0
tmax = 20
y0 = np.array([1.9, 1.7])

t, y = RK4(lveq, h, t0, tmax, y0)

plt.plot(t, y[:, 0], label="x (prey)")
plt.plot(t, y[:, 1], label="y (predator)")

plt.xlabel("t")
plt.ylabel("Population")
plt.title("Lotka-Volterra Equation")
plt.legend()
plt.grid(True)
plt.show()