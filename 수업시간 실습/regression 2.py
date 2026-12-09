import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# 1. 원본 데이터
X = np.arange(1, 11).reshape(10, 1)
y = np.array([7, 8, 7, 13, 16, 15, 19, 23, 18, 21]).reshape(10, 1)

# 2. 입력에 x² 추가
X_2 = np.c_[X, X**2]

# 3. 2차 회귀 학습
reg = LinearRegression()
reg.fit(X_2, y)

w0 = reg.intercept_[0]
w1 = reg.coef_[0, 0]
w2 = reg.coef_[0, 1]

print("w0 (절편):", w0)
print("w1 (x의 계수):", w1)
print("w2 (x²의 계수):", w2)
print(f"회귀식: y = {w0:.4f} + ({w1:.4f})*x + ({w2:.4f})*x²")

# 4. 곡선을 그릴 촘촘한 x값
X_new = np.linspace(0, 11, 500).reshape(-1, 1)
X_new_2 = np.c_[X_new, X_new**2]
y_pred = reg.predict(X_new_2)

# 5. 그래프
plt.figure(figsize=(8, 5))
plt.plot(X, y, "ro", label="Original data")
plt.plot(X_new, y_pred, "b-", label="Quadratic regression")
plt.xlim(0, 11)
plt.ylim(0, 30)
plt.xlabel("x")
plt.ylabel("y")
plt.title("Degree 2: Quadratic regression")
plt.legend()
plt.tight_layout()
plt.show()