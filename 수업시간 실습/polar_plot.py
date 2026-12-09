"""출처: lecture 3_Python_app2, 6쪽."""

import matplotlib.pyplot as plt
import numpy as np

theta = np.linspace(0, np.pi, 100)
plt.polar(theta, np.sin(theta) * np.cos(theta), c="k")
plt.title("Polar Plot of sin(x)*cos(x)")
plt.show()
