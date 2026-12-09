"""출처: lecture 3_Python_app2, 8–11쪽. 2차 피팅 및 차수별 결정계수 비교."""

import matplotlib.pyplot as plt
import numpy as np

from lecture_data import load_data

x, y = load_data(__file__, "input.csv").T
new_x = np.linspace(0, 1)
coefficients = np.polyfit(x, y, 2)
fit = np.poly1d(coefficients)
a, b, c = coefficients
plt.figure()
plt.scatter(x, y, label="Original Data", color="blue")
plt.plot(new_x, fit(new_x), label="Fitted Polynomial", color="red")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.title(f"Polynomial Fit (Degree: 2)\nEquation: {a:.2f}x² {b:+.2f}x {c:+.2f}")
plt.grid(True)

sst = np.sum((y - np.mean(y)) ** 2)
degrees = [1, 2, 3, 4, 5, 8, 14, 18]
fig, axes = plt.subplots(4, 2, figsize=(8, 10), layout="constrained")
for degree, ax in zip(degrees, axes.flat):
    coefficients = np.polyfit(x, y, degree)
    fit = np.poly1d(coefficients)
    sse = np.sum((y - fit(x)) ** 2)
    r2 = 1 - sse / sst
    print(f"DEG: {degree}, R²: {r2:.3f}")
    print(coefficients)
    ax.set(xlim=(0, 1), ylim=(-1, 1))
    ax.text(0.05, -0.9, f"DEG: {degree}, R²: {r2:.3f}", fontsize=10)
    ax.plot(x, y, "k.")
    ax.plot(new_x, fit(new_x), "--r")
fig.savefig("01_data_fitting.png", bbox_inches="tight")
plt.show()
