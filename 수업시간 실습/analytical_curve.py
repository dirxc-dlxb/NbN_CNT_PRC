"""출처: lecture 3_Python_app1_add, 17, 19–20쪽."""

import matplotlib.pyplot as plt
import numpy as np

x = np.linspace(0, 5)
y = np.cos(x) * np.cosh(x) - 1

plt.figure()
plt.plot(x, y)

plt.figure()
plt.plot(x, y, color="r", linestyle="--", linewidth=2.5)
plt.grid()
plt.xlabel("x")
plt.ylabel("f(x)")
plt.title("Plot of cos(x)*cosh(x) - 1")
plt.show()
