import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

# 1. 강의자료의 원본 데이터
X = np.arange(1, 11).reshape(-1, 1)
y = np.array([7, 8, 7, 13, 16, 15, 19, 23, 18, 21])

# 2. 각 x를 [x, x², ..., x⁷]으로 변환하고 7차 회귀 학습
polynomial = PolynomialFeatures(degree=7, include_bias=False)
$file = (Get-Item -LiteralPath '.\boston housing.py').FullName
$old = 'fetch_openml(name="boston", version=1, as_frame=True)'
$new = 'fetch_openml(name="boston", version=1, as_frame=True, parser="liac-arff")'
$code = [System.IO.File]::ReadAllText($file)

if ($code.Contains($old)) {
    [System.IO.File]::WriteAllText($file, $code.Replace($old, $new))
}

if ([System.IO.File]::ReadAllText($file).Contains($new)) {
    Select-String -LiteralPath $file -SimpleMatch $new
    & '.\.venv\Scripts\python.exe' $file
} else {
    Write-Host '현재 파일에서 찾은 fetch_openml 줄:'
    Select-String -LiteralPath $file -SimpleMatch 'fetch_openml'
}boston = fetch_openml(name="boston", version=1, as_frame=True, parser="liac-arff")

reg = LinearRegression(tol=1e-15)
reg.fit(X_7, y)

# 3. 절편 w0와 계수 w1~w7 출력
w0 = reg.intercept_
w = reg.coef_

print(f"w0 (절편) = {w0:.6f}")
for degree, coefficient in enumerate(w, start=1):
    print(f"w{degree} (x^{degree}) = {coefficient:.6f}")

# 4. x = 2일 때 직접 계산한 값과 모델 예측값 비교
powers_of_2 = np.array([2, 4, 8, 16, 32, 64, 128])
y_manual = powers_of_2 @ w + w0
y_model = reg.predict(polynomial.transform([[2]]))[0]

print(f"\nx = 2 직접 계산값 = {y_manual:.6f}")
print(f"x = 2 모델 예측값 = {y_model:.6f}")

# 5. 같은 회귀식을 서로 다른 간격에서 계산
y_7 = X_7 @ w + w0                         # 원래 x값 10개
X_new = np.arange(1, 10.5, 0.01).reshape(-1, 1)
y_7_new = reg.predict(polynomial.transform(X_new))  # 0.01 간격

# 6. 두 그래프를 한 창에서 비교
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4), sharey=True)

ax1.plot(X[:, 0], y_7, color="tab:blue")
ax1.set_title("Predictions at 10 data points")

ax2.plot(X_new[:, 0], y_7_new, color="tab:blue")
ax2.set_title("7th-degree polynomial curve")

for ax in (ax1, ax2):
    ax.plot(X[:, 0], y, "ro", label="Data")
    ax.set_xlim(0.5, 10.5)
    ax.set_ylim(0, 30)
    ax.set_xlabel("x")
    ax.legend()

ax1.set_ylabel("y")
fig.tight_layout()
plt.show()