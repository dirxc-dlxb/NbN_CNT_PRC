"""출처: lecture5p_2_lin_reg, 7–8쪽. NumPy 3차 피팅 및 결정계수."""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import r2_score

x = [1, 2, 3, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 21, 22]
y = [100, 90, 80, 60, 60, 55, 60, 65, 70, 70, 75, 76, 78, 79, 90, 99, 99, 100]

mymodel = np.poly1d(np.polyfit(x, y, 3))
myline = np.linspace(1, 22, 100)
r2 = r2_score(y, mymodel(x))
plt.scatter(x, y, color="blue", label="Data Points")
plt.plot(myline, mymodel(myline), color="red", label=f"Regression Line (R² = {r2:.2f})")
plt.xlabel("X")
plt.ylabel("Y")
plt.title("Polynomial Regression with R² Score")
plt.legend()
plt.show()
