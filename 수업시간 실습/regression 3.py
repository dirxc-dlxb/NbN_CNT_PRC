import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

# 1. 원본 데이터
X = np.arange(1, 11).reshape(10, 1)
y = np.array([7, 8, 7, 13, 16, 15, 19, 23, 18, 21]).reshape(10, 1)

# 2. x, x², x³ 생성
polynomial = PolynomialFeatures(degree=3, include_bias=False)
X_3 = polynomial.fit_transform(X)

# 3. 3차 회귀 학습
reg = LinearRegression()
reg.fit(X_3, y)

w0 = reg.intercept_[0]
w1, w2, w3 = reg.coef_[0]

print("w0 (절편):", w0)
print("w1 (x의 계수):", w1)
print("w2 (x²의 계수):", w2)
print("w3 (x³의 계수):", w3)

print(
    f"\n회귀식: y = {w0:.4f}"
    f" + ({w1:.4f})*x"
    f" + ({w2:.4f})*x²"
    f" + ({w3:.4f})*x³"
)

# 4. x = 2에서 직접 계산한 값과 모델 예측 비교
y_manual = w0 + w1 * 2 + w2 * 2**2 + w3 * 2**3
y_model = reg.predict(polynomial.transform([[2]]))[0, 0]

print("\nx = 2일 때")
print("직접 계산:", y_manual)
print("모델 예측:", y_model)

# 5. 부드러운 곡선을 그리기 위한 예측
X_new = np.linspace(0, 11, 500).reshape(-1, 1)
X_new_3 = polynomial.transform(X_new)
y_pred = reg.predict(X_new_3)

# 6. 원본 데이터와 3차 회귀 곡선
plt.figure(figsize=(8, 5))
plt.plot(X, y, "ro", label="Original data")
plt.plot(X_new, y_pred, "b-", label="Cubic regression")
plt.xlim(0, 11)
plt.ylim(0, 30)
plt.xlabel("x")
plt.ylabel("y")
plt.title("Degree 3: Cubic regression")
plt.legend()
plt.tight_layout()
plt.show()