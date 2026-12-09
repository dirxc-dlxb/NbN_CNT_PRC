import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import PolynomialFeatures


# 1. Boston Housing 데이터 불러오기
# 처음 실행할 때는 OpenML에서 데이터를 다운로드한다.
print("Boston Housing 데이터를 불러오는 중...", flush=True)
boston = fetch_openml(name="boston", version=1, as_frame=True)

X_df = boston.data.astype(float)
y = boston.target.to_numpy(dtype=float)

# 원래 특성 13개에 제곱항과 두 특성의 곱을 추가한다.
poly = PolynomialFeatures(degree=2, include_bias=False)
X = poly.fit_transform(X_df)
feature_names = poly.get_feature_names_out()

print("원본 데이터:", X_df.shape)
print("2차 확장 후:", X.shape)
print("집값 데이터:", y.shape)
print(X_df.head())


# 2. 강의자료와 같은 순서로 섞고 훈련용과 테스트용으로 분할
indices = np.random.RandomState(3).permutation(len(y))
cut = int(len(y) * 3 / 4)
train_idx, test_idx = indices[:cut], indices[cut:]

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

print("훈련 데이터:", X_train.shape)
print("테스트 데이터:", X_test.shape)


# 3. 훈련 데이터의 평균과 표준편차로 양쪽 데이터를 표준화
mean = X_train.mean(axis=0)
std = X_train.std(axis=0)
std[std == 0] = 1.0

X_train_s = (X_train - mean) / std
X_test_s = (X_test - mean) / std


# 4. 일반 선형회귀(OLS)를 학습하고 계수 확인
ols = LinearRegression().fit(X_train, y_train)
ols_std = LinearRegression().fit(X_train_s, y_train)

print("\n[OLS]")
print(f"훈련 R² = {ols.score(X_train, y_train):.3f}")
print(f"테스트 R² = {ols.score(X_test, y_test):.3f}")
print(f"테스트 MSE = {mean_squared_error(y_test, ols.predict(X_test)):.3f}")

order = np.argsort(ols.coef_)
for label, positions in [
    ("가장 큰 계수 3개", order[-3:][::-1]),
    ("가장 작은 계수 3개", order[:3]),
]:
    print(label)
    for i in positions:
        print(f"  {feature_names[i]:16s} {ols.coef_[i]:10.3f}")


# 5. Ridge와 Lasso에서 alpha에 따른 점수와 계수 변화 비교
# 그래프는 0부터 10까지 0.1 간격, 표에는 강의의 0.05도 포함한다.
plot_alphas = [i / 10 for i in range(101)]
report_alphas = [0, 0.05, 0.1, 0.5, 1, 10]
coef_markers = {0.1: ".", 0.5: "v", 1: "o", 10: "P"}

for name in ["Ridge", "Lasso"]:
    scores = {}
    coefficients = {}

    print(f"\n[{name}]")
    print(f"{'alpha':>6} {'훈련 R²':>10} {'테스트 R²':>10} "
          f"{'테스트 MSE':>12} {'0이 아닌 계수':>12}")

    for alpha in sorted(set(plot_alphas + report_alphas)):
        if alpha == 0:
            # 규제가 없는 경우는 표준화한 OLS로 계산한다.
            model = ols_std
        elif name == "Ridge":
            model = Ridge(alpha=alpha).fit(X_train_s, y_train)
        else:
            model = Lasso(alpha=alpha, max_iter=10000).fit(X_train_s, y_train)

        train_r2 = model.score(X_train_s, y_train)
        test_r2 = model.score(X_test_s, y_test)
        scores[alpha] = (train_r2, test_r2)

        if alpha in report_alphas:
            mse = mean_squared_error(y_test, model.predict(X_test_s))
            count = np.count_nonzero(model.coef_)
            print(f"{alpha:6.2f} {train_r2:10.3f} {test_r2:12.3f} "
                  f"{mse:14.3f} {count:12d}")

        if alpha in coef_markers:
            coefficients[alpha] = model.coef_

    # 왼쪽 그래프: alpha에 따른 훈련 점수와 테스트 점수
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    train_scores, test_scores = zip(*(scores[a] for a in plot_alphas))

    ax1.plot(plot_alphas, train_scores, label="Train")
    ax1.plot(plot_alphas, test_scores, label="Test")
    ax1.set(xlabel="Alpha", ylabel="R²", title=f"{name}: train and test scores")
    ax1.grid(linestyle="--", alpha=0.4)
    ax1.legend()

    # 오른쪽 그래프: 104개 특성 각각의 회귀계수
    ax2.plot(ols.coef_, "p", markersize=4, label="OLS (unscaled)")
    ax2.plot(ols_std.coef_, "x", markersize=4, label="OLS (standardized)")

    for alpha, marker in coef_markers.items():
        ax2.plot(coefficients[alpha], marker, markersize=4,
                 label=f"{name} alpha={alpha}")

    ax2.axhline(0, color="gray", linewidth=0.7)
    ax2.set(xlabel="Feature index", ylabel="Coefficient",
            title=f"{name}: coefficient comparison")
    ax2.legend(fontsize=8)
    fig.tight_layout()

plt.show()