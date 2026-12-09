"""출처: lecture 3_Python_app1_add, 11, 21–22쪽."""

import matplotlib.pyplot as plt

x = [1, 2, 3]
y = [3, 1, 4]
z = [3, 2, 3]

plt.figure()
plt.plot(x, y)

plt.figure()
plt.scatter(x, y, marker="s", c="b", edgecolors="r")

plt.figure()
plt.plot(x, y, marker="s", markeredgecolor="r", markerfacecolor="g", label="y")
plt.plot(x, z, marker="s", ls="--", mec="k", mfc="w", label="z")
plt.legend(loc="lower right")
plt.show()
