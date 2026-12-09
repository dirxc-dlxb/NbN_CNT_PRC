"""출처: lecture 4_Simulation2, 9쪽. Heun 해와 해석해를 비교한다."""

import matplotlib.pyplot as plt
import numpy as np

from euler_ex2 import f, fa
from Heun_function import heun

t0, tf, y0, h = 0, 80, 0, 10
t, y = heun(f, y0, t0, tf, h)
ta = np.linspace(t0, tf)

plt.scatter(t, y, c="b", marker="o", label="Heun Method")
plt.plot(ta, fa(ta), c="k", ls="--", label="True Solution")
plt.grid()
plt.title("Comparison of true solution and Heun method")
plt.xlabel("t")
plt.ylabel("y")
plt.legend()
plt.show()
