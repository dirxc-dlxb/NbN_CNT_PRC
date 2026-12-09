import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

# 1. 데이터
X = np.arange(1, 11).reshape(-1, 1)
y = np.array([7, 8, 7, 13, 16, 15, 19, 23, 18, 21])

# 2. 각 x를 [x, x², x³]으로 변환
polynomial = PolynomialFeatures(degree=3, include_bias=False)
X_3_poly = polynomial.fit_transform(X)

# 3. 3차 다항회귀 학습
reg = LinearRegression()
reg.fit(X_3_poly, y)

w0 = reg.intercept_
w1, w2, w3 = reg.coef_

print(f"w0 (절편) = {w0:.6f}")
print(f"w1 (x)    = {w1:.6f}")
print(f"w2 (x²)   = {w2:.6f}")
print(f"w3 (x³)   = {w3:.6f}")

# 4. x = 2일 때 직접 계산한 값과 모델 예측값 비교
x = 2
y_manual = w0 + w1*x + w2*x**2 + w3*x**3
y_model = reg.predict(polynomial.transform([[x]]))[0]

print(f"\nx = 2 직접 계산값 = {y_manual:.6f}")
print(f"x = 2 모델 예측값 = {y_model:.6f}")

# 5. 원래 x값 10개에서 예측한 결과
y_pred_3 = reg.predict(X_3_poly)

# 6. x를 0.01 간격으로 촘촘하게 잡아 매끄러운 회귀곡선 그리기
X_new = np.arange(-5, 15, 0.01).reshape(-1, 1)
y_new = reg.predict(polynomial.transform(X_new))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

ax1.plot(X[:, 0], y_pred_3, color="tab:blue")
ax1.set_title("Predictions at 10 data points")

ax2.plot(X_new[:, 0], y_new, color="tab:orange")
ax2.set_title("Smooth cubic regression curve")

for ax in (ax1, ax2):
    ax.plot(X[:, 0], y, "ro")
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 30)
    ax.set_xlabel("x")
    ax.set_ylabel("y")

fig.tight_layout()
plt.show()