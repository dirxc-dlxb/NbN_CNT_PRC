import numpy as np
from matplotlib import pyplot as plt
from sklearn.linear_model import LinearRegression

print(np.pi)

# 1. 사인 함수 데이터 생성
N = 100
X = np.linspace(0, 2 * np.pi, N).reshape(N, 1)
print(X[:5])

y = np.sin(X)

plt.figure()
plt.plot(X, y)
plt.scatter(X, y)
plt.title("sine wave")
plt.show()

# 2. 랜덤 노이즈 추가
np.random.seed(1)
y += 0.3 * np.random.rand(N, 1)

plt.figure()
plt.scatter(X, y)
plt.title("sine wave noise data")
plt.show()

# 원래 사인 함수와 노이즈 데이터 함께 표시
plt.figure()
plt.plot(X, np.sin(X))
plt.scatter(X, y)
plt.title("sine wave data")
plt.show()

# 3. 데이터 순서 섞기
np.random.seed(10)
idx = np.random.permutation(N)
print(idx)

shuffle_X = X[idx]
shuffle_y = y[idx]

print(shuffle_X[:3])
print(shuffle_y[:3])

# 4. 학습 데이터와 테스트 데이터를 3:1로 나누기
n = int(N * (3 / 4))

X_train = shuffle_X[:n]
y_train = shuffle_y[:n]

X_test = shuffle_X[n:]
y_test = shuffle_y[n:]

plt.figure()
plt.scatter(X_train, y_train, label="train")
plt.legend()
plt.title("sine wave train data")
plt.show()

plt.figure()
plt.scatter(X_test, y_test, label="test")
plt.legend()
plt.title("sine wave test data")
plt.show()

# 5. 선형 회귀 모델 학습
reg = LinearRegression()
reg.fit(X_train, y_train)

print("W0: ", reg.intercept_)
print("W1: ", reg.coef_)

# 6. 학습 데이터의 예측 결과
Pred = reg.predict(X_train)

plt.figure()
plt.scatter(X_train, Pred, label="pred")
plt.scatter(X_train, y_train, label="target")
plt.legend()
plt.title("train data")
plt.show()

# 7. 테스트 데이터의 예측 결과
plt.figure()
plt.scatter(X_test, reg.predict(X_test), label="pred")
plt.scatter(X_test, y_test, label="target")
plt.legend()
plt.title("test data")
plt.show()

# ===== Linear regression 3: Polynomial Regression =====
from sklearn.preprocessing import PolynomialFeatures

# 1. x를 x, x², x³으로 확장
polynomial = PolynomialFeatures(degree=3, include_bias=False)
sin_new_feature = polynomial.fit_transform(X)

print("기존 X[1]:", X[1])
print("Feature가 추가된 X[1]:", sin_new_feature[1])
print(sin_new_feature)

# 2. 앞에서 사용한 순서대로 데이터 섞기
shuffle_X = sin_new_feature[idx]
shuffle_y = y[idx]

print(shuffle_X[:3])
print(shuffle_y[:3])

# 3. 학습 데이터와 테스트 데이터를 3:1로 나누기
n = int(N * (3 / 4))

X_train = shuffle_X[:n]
y_train = shuffle_y[:n]

X_test = shuffle_X[n:]
y_test = shuffle_y[n:]

# 4. 3차 다항 회귀 모델 학습
reg = LinearRegression()
reg.fit(X_train, y_train)

print("W0:", reg.intercept_)
print("W1, W2, W3:", reg.coef_)

# 5. 학습 데이터 예측
Pred = reg.predict(X_train)

plt.figure()
plt.scatter(X_train[:, 0], Pred, label="pred")
plt.scatter(X_train[:, 0], y_train, label="target")
plt.legend()
plt.title("Polynomial regression: train data")
plt.show()

# 6. 테스트 데이터 예측
test_Pred = reg.predict(X_test)

plt.figure()
plt.scatter(X_test[:, 0], test_Pred, label="pred")
plt.scatter(X_test[:, 0], y_test, label="target")
plt.legend()
plt.title("Polynomial regression: test data")
plt.show()

# 7. 전체 데이터 예측
X_all = shuffle_X[:]
y_all = shuffle_y[:]

all_Pred = reg.predict(X_all)

plt.figure()
plt.scatter(X_all[:, 0], all_Pred, label="pred")
plt.scatter(X_all[:, 0], y_all, label="target")
plt.legend()
plt.title("Polynomial regression: all data")
plt.show()