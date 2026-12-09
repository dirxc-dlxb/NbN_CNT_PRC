"""출처: lecture5p_5_logistic_reg, 7–11쪽. Wisconsin Breast Cancer 데이터 실습."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

br_cancer = load_breast_cancer()
print(br_cancer.DESCR)
print(br_cancer.feature_names)
print(br_cancer.target_names)

x = pd.DataFrame(br_cancer.data, columns=br_cancer.feature_names)
y = pd.Series(1 - br_cancer.target)  # 1은 악성, 0은 양성
print(x.head())
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.3, random_state=1234, stratify=y,
)
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

feature = "worst concave points"
plt.figure()
plt.scatter(x[feature], y, alpha=0.5, label="Data points")
plt.ylabel("malignant (1) or benign (0)")
plt.xlabel(feature)
plt.title("Breast Cancer Diagnosis vs. Worst Concave Points")
plt.yticks([0, 1])
plt.legend()
plt.grid(alpha=0.3)

x_sigmoid = np.arange(-10.0, 10.0, 0.2)
sigmoid = 1 / (1 + np.exp(-x_sigmoid))
plt.figure()
plt.plot(x_sigmoid, sigmoid)
plt.title("Sigmoid Function")
plt.axhline(0.5, color="gray", linestyle="--")
plt.axvline(0, color="gray", linestyle="--")
plt.grid(alpha=0.3)

model = LogisticRegression(solver="lbfgs", max_iter=1000).fit(x_train_scaled, y_train)
y_pred = model.predict(x_test_scaled)
print("Predictions:", y_pred)
print(f"Model accuracy: {model.score(x_test_scaled, y_test):.2f}")

# 단일 특성 모델은 교안의 시각화에 사용한다.
X = x[[feature]]
X_scaled = StandardScaler().fit_transform(X)
logreg = LogisticRegression(C=1000, max_iter=1000).fit(X_scaled, y)
example_df = pd.DataFrame({
    feature: X[feature],
    "diagnosis": y,
    "logistic_preds": logreg.predict_proba(X_scaled)[:, 1],
}).sort_values(by=feature)

plt.figure()
plt.scatter(example_df[feature], example_df["diagnosis"], label="Data points")
plt.plot(example_df[feature], example_df["logistic_preds"], color="red", label="Logistic Regression")
plt.ylabel("malignant (1) or benign (0)")
plt.xlabel(feature)
plt.title("Logistic Regression Predictions")
plt.legend()
plt.show()
