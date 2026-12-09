"""출처: lecture 2_Python_basic1, 9쪽. 사인 함수의 선과 산점도."""

import matplotlib.pyplot as plt
import numpy as np

# 캡처에는 X의 정의가 보이지 않아 그림의 범위에 맞추어 생성한다.
X = np.linspace(-np.pi / 2, np.pi / 2, 30)
y = np.sin(X)
plt.plot(X, y)
plt.scatter(X, y)
plt.show()
