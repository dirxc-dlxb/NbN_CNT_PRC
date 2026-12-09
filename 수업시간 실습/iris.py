from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score


# 1. 저장 위치: 이 파이썬 파일이 있는 폴더
save_dir = Path(__file__).resolve().parent

# 2. Iris 데이터 불러오기
iris = load_iris()

print("===== Iris 데이터 정보 =====")
print("Keys:", iris.keys())
print("\n데이터 설명:\n", iris.DESCR[:2000])
print("\n특성 이름:", iris.feature_names)
print("품종 이름:", iris.target_names)
print("\n특성 데이터:\n", iris.data)
print("\n정답 번호:\n", iris.target)

# 3. 데이터프레임 생성 및 CSV 저장
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df["target"] = iris.target
df["variety"] = iris.target_names[iris.target]

csv_path = save_dir / "iris_dataset.csv"
df.to_csv(csv_path, index=False, encoding="utf-8-sig")

print("\nCSV 저장 위치:", csv_path)

# 4. 저장한 CSV 파일 다시 읽기
data = pd.read_csv(csv_path)

print("\n===== CSV 데이터 확인 =====")
print(data.head())
print("\n데이터 크기:", data.shape)
print("\n품종별 데이터 개수:")
print(data["variety"].value_counts())

# 5. Sepal width vs. sepal length 산점도
fig, ax = plt.subplots(figsize=(8, 6))

colors = ["tab:blue", "tab:orange", "tab:green"]

for variety, color in zip(iris.target_names, colors):
    subset = data[data["variety"] == variety]
    ax.scatter(
        subset["sepal length (cm)"],
        subset["sepal width (cm)"],
        label=variety,
        color=color,
        alpha=0.8,
        edgecolors="black",
        linewidths=0.4,
    )

ax.set_xlabel("Sepal length (cm)")
ax.set_ylabel("Sepal width (cm)")
ax.set_title("Iris dataset: Sepal width vs. Sepal length")
ax.legend(title="Species")
ax.grid(alpha=0.25)

fig.tight_layout()
graph_path = save_dir / "iris_scatter.png"
fig.savefig(graph_path, dpi=300)

# 6. 입력 특성 X와 정답 y 나누기
# X: 꽃받침 길이/너비, 꽃잎 길이/너비
# y: 붓꽃 품종
X = data[iris.feature_names]
y = data["variety"]

# 7. 학습 데이터 70%, 테스트 데이터 30%로 분리
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=0,
)

print("\n===== 학습/테스트 데이터 크기 =====")
print("X_train:", X_train.shape)
print("X_test :", X_test.shape)
print("y_train:", y_train.shape)
print("y_test :", y_test.shape)

# 8. KNN 모델 생성 및 학습
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)

# 9. 새로운 붓꽃의 품종 예측
# 순서: sepal length, sepal width, petal length, petal width
new_flower = pd.DataFrame(
    [[5.0, 2.9, 1.0, 0.2]],
    columns=iris.feature_names,
)

prediction = knn.predict(new_flower)

print("\n===== 새로운 데이터 예측 =====")
print(new_flower.to_string(index=False))
print("예측 품종:", prediction[0])

# 10. 테스트 데이터 예측 및 정확도 확인
y_pred = knn.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("\n===== 테스트 결과 =====")
print("테스트 세트 예측값:")
print(y_pred)
print(f"\n테스트 정확도: {accuracy:.4f}")
print(f"테스트 정확도(%): {accuracy * 100:.2f}%")

# 11. 실제 품종과 예측 품종 비교 및 저장
result = X_test.copy()
result["actual"] = y_test
result["predicted"] = y_pred
result["correct"] = result["actual"] == result["predicted"]

result_path = save_dir / "knn_predictions.csv"
result.to_csv(result_path, index=False, encoding="utf-8-sig")

print("\n===== 실제값과 예측값 비교 =====")
print(result.to_string(index=False))

print("\n===== 저장 완료 =====")
print("데이터:", csv_path)
print("그래프:", graph_path)
print("예측 결과:", result_path)

# 그래프 창 표시
plt.show()