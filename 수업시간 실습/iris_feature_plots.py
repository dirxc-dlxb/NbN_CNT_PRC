"""출처: lecture5p_1_knn(iris), 7쪽. 붓꽃 특성 네 쌍의 산점도."""

import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

iris = load_iris()
pairs = ((0, 1), (2, 3), (0, 2), (1, 3))
_, axes = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
for ax, (first, second) in zip(axes.flat, pairs):
    dots = ax.scatter(iris.data[:, first], iris.data[:, second], c=iris.target)
    handles, _ = dots.legend_elements()
    ax.legend(handles, iris.target_names, title="Classes", loc="lower right")
    ax.set(xlabel=iris.feature_names[first], ylabel=iris.feature_names[second])
plt.show()
