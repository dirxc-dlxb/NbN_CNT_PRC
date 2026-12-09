"""출처: lecture5p_4_overfitting_ridge_reg(코드수정), 8–10쪽.

기존 7차 다항회귀와 같은 데이터로 Ridge 적용 전후를 비교한다.
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import PolynomialFeatures

X = np.arange(1, 11).reshape(-1, 1)
y = np.array([7, 8, 7, 13, 16, 15, 19, 23, 18, 21])
polynomial = PolynomialFeatures(degree=7, include_bias=False)
X_7 = polynomial.fit_transform(X)
X_new = np.arange(1, 10.5, 0.01).reshape(-1, 1)
X_new_7 = polynomial.transform(X_new)
ordinary = LinearRegression().fit(X_7, y)
y_without_ridge = ordinary.predict(X_new_7)

for alpha in (1.0, 0.001, 100, 10_000_000):
    ridge = Ridge(alpha=alpha, solver="svd").fit(X_7, y)
    print(f"alpha: {alpha:g}, w0: {ridge.intercept_:.3f}")
    print([f"{weight:.3f}" for weight in ridge.coef_])

    plt.figure(figsize=(13, 7))
    plt.plot(X[:, 0], y, "ro", label="Original")
    plt.plot(X_new[:, 0], y_without_ridge, label="Without Ridge")
    plt.plot(X_new[:, 0], ridge.predict(X_new_7), label="Ridge Regression")
    plt.title(f"Alpha = {alpha:g}")
    plt.ylim(0, 30)
    plt.legend()
plt.show()
