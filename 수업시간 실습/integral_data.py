"""출처: lecture 3_Python_app4, 12–13쪽.

교안에 보이는 가우시안 함수와 두 성분을 피팅·적분하라는 과제 조건을 사용했다.
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import curve_fit

from lecture_data import load_data


def particle(x, a, b, c):
    return a * np.exp(-((x - b) ** 2) / (2 * c**2))


def spectrum(x, a1, b1, c1, a2, b2, c2):
    return particle(x, a1, b1, c1) + particle(x, a2, b2, c2)


if __name__ == "__main__":
    energy, count = load_data(__file__, "hist2.csv", delimiter=",").T
    initial = (1100, 1.0, 0.2, 550, 2.0, 0.5)
    bounds = (
        (0, energy.min(), 0.001, 0, 1.5, 0.001),
        (np.inf, 1.5, np.inf, np.inf, energy.max(), np.inf),
    )
    params, _ = curve_fit(spectrum, energy, count, p0=initial, bounds=bounds)
    x = np.linspace(energy.min(), energy.max(), 1000)
    a = particle(x, *params[:3])
    b = particle(x, *params[3:])
    area_a = trapezoid(a, x=x)
    area_b = trapezoid(b, x=x)
    print(f"A/B = {area_a / area_b:.3f}")

    plt.bar(energy, count, width=np.median(np.diff(energy)), color="0.7", label="Measured")
    plt.plot(x, a, label="Particle A")
    plt.plot(x, b, label="Particle B")
    plt.plot(x, a + b, "k--", label="A + B")
    plt.xlabel("Energy")
    plt.ylabel("Count")
    plt.grid(True)
    plt.legend()
    plt.show()
