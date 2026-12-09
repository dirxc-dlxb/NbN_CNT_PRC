"""출처: lecture5p_1_knn(iris), 3쪽 마지막 줄의 K=5 실습."""

import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier

x = [4, 5, 10, 4, 3, 11, 14, 8, 10, 12]
y = [21, 19, 24, 17, 16, 25, 24, 22, 21, 21]
classes = [0, 0, 1, 0, 0, 1, 1, 0, 1, 1]
data = list(zip(x, y))
new_x, new_y = 8, 21

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(data, classes)
prediction = knn.predict([(new_x, new_y)])[0]

print(f"K=5 prediction: {prediction}")
plt.scatter(x + [new_x], y + [new_y], c=classes + [prediction])
plt.text(new_x - 1.7, new_y - 0.7, f"new point, class: {prediction}")
plt.show()
