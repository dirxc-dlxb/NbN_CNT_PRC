"""출처: lecture 3_Python_app1_add, 15–16쪽."""

import matplotlib.pyplot as plt

from lecture_data import load_data

x, y = load_data(__file__, "input.csv").T
plt.scatter(x, y)
plt.xlim(0, 1)
plt.ylim(-1.5, 1.5)
plt.grid(True)
plt.show()
