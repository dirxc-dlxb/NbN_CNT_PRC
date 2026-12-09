import matplotlib.pyplot as plt

x = [1, 2, 3, 4, 5]
y = [2, 3, 5, 7, 11]
z = [1, 4, 9, 16, 25]
plt.plot(x, y, label="y = f(x)", color="red", marker="o")
plt.plot(x, z, label="z = g(x)", color="blue", marker="s")
plt.xlabel("x")
plt.ylabel("y")
plt.title("Plot of y = f(x) and z = g(x)")
plt.legend()
plt.show()