"""출처: lecture 4_Simulation2, 6–8쪽. 반복 수정기를 사용하는 Heun 방법."""

import numpy as np

from Euler_function import time_points


def heun(f, y0, t0, tf, h, ea=1e-7):
    # 교안의 수식대로 f(t_i, y_i)에 간격을 곱하고 y[0]에 초기값을 둔다.
    t = list(time_points(t0, tf, h))
    y = [y0]
    for left, right in zip(t[:-1], t[1:]):
        step = right - left
        initial = y[-1]
        slope = f(left, initial)
        estimate = initial + slope * step
        for _ in range(1000):
            corrected = initial + (slope + f(right, estimate)) * step / 2
            if abs(corrected - estimate) <= ea * max(abs(corrected), 1e-15):
                break
            estimate = corrected
        else:
            raise RuntimeError("Heun 수정 단계가 수렴하지 않았습니다. h를 줄이세요.")
        y.append(corrected)
    return np.asarray(t), np.asarray(y)
