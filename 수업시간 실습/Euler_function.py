"""출처: lecture 4_Simulation1, 7쪽. 초기값 문제의 전진 오일러 방법."""

from math import ceil


def time_points(t0, tf, h):
    if h <= 0 or tf < t0:
        raise ValueError("h는 양수이고 tf는 t0 이상이어야 합니다.")

    yield t0
    for i in range(1, ceil((tf - t0) / h) + 1):
        next_t = min(t0 + i * h, tf)
        yield next_t
        if next_t == tf:
            break


def euler(f, y0, t0, tf, h):
    t = list(time_points(t0, tf, h))
    y = [y0]
    for left, right in zip(t[:-1], t[1:]):
        y.append(y[-1] + f(left, y[-1]) * (right - left))
    return t, y
