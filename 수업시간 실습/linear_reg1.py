"""출처: lecture5p_2_lin_reg, 4–6쪽. SciPy 선형 회귀 및 x=10에서 예측."""

import matplotlib.pyplot as plt
from scipy import stats

x = [5, 7, 8, 7, 2, 17, 2, 9, 4, 11, 12, 9, 6]
y = [99, 86, 87, 88, 111, 86, 103, 87, 94, 78, 77, 85, 86]

slope, intercept, r, p, std_err = stats.linregress(x, y)


def myfunc(x):
    return slope * x + intercept


if __name__ == "__main__":
    mymodel = list(map(myfunc, x))
    plt.scatter(x, y, color="blue", label="Data Points")
    plt.plot(x, mymodel, color="red", label=f"Regression Line (r={r:.2f}, std_err={std_err:.2f})")
    plt.legend()
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.title("Linear Regression Plot")
    print(myfunc(10))
    plt.show()
