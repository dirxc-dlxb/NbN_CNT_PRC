"""출처: lecture 3_Python_app2, 2쪽. 여러 figure에 삼각함수 그리기."""

import matplotlib.pyplot as plt
import numpy as np

x = np.linspace(0, np.pi, 100)
plt.figure()
plt.plot(x, np.sin(x), c="k", label="sin(x)")
plt.plot(x, np.cos(x), c="k", ls="--", label="cos(x)")
plt.grid()
plt.xlabel("x")
plt.ylabel("sin(x) and cos(x)")
plt.title("trig functions")
plt.legend()

plt.figure()
plt.plot(np.sin(x), np.cos(x), c="k")
plt.grid()
plt.xlabel("sin(x)")
plt.ylabel("cos(x)")
plt.title("cos(x) vs sin(x) for x = 0 to pi")
plt.show()
