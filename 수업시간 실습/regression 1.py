import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# 1. 실습 데이터
X = np.arange(1, 11).reshape(10, 1)
y = np.array([7, 8, 7, 13, 16, 15, 19, 23, 18, 21]).reshape(10, 1)

# 2. 원본 데이터 확인
plt.figure(figsize=(8, 5))
plt.plot(X, y, "ro", label="Original data")
plt.xlim(0, 11)
plt.ylim(0, 30)
plt.xlabel("x")
plt.ylabel("y")
plt.title("Original data")
plt.legend()
plt.tight_layout()
plt.show()

# 첫 번째 그래프 창을 닫으면 다음 코드가 실행됨

# 3. 1차 회귀: y = w0 + w1*x
reg = LinearRegression()
reg.fit(X, y)

w0 = reg.intercept_[0]
w1 = reg.coef_[0, 0]

print("w0 (절편):", w0)
print("w1 (기울기):", w1)
print(f"회귀식: y = {w0:.4f} + {w1:.4f} * x")

# 4. 학습한 모델로 예측
y_pred = reg.predict(X)

# 5. 원본 데이터와 회귀 직선 비교
plt.figure(figsize=(8, 5))
plt.plot(X, y, "ro", label="Original data")
plt.plot(X, y_pred, "b-", label="Linear regression")
plt.xlim(0, 11)
plt.ylim(0, 30)
plt.xlabel("x")
plt.ylabel("y")
plt.title("Degree 1: Linear regression")
plt.legend()
plt.tight_layout()
plt.show()