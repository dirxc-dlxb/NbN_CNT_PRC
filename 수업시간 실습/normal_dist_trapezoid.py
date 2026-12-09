"""출처: lecture 3_Python_app4, 9쪽. 사다리꼴 적분으로 정규분포 확률을 계산한다."""

from pathlib import Path
import sys

import numpy as np

# 실습에 있는 사다리꼴 적분 모듈의 trap2를 그대로 사용한다.
if __name__ == "__main__":
    practice_dir = Path(__file__).resolve().parents[2] / "수업시간 실습"
    sys.path.insert(0, str(practice_dir))
    from Trap1_function import trap2

    def stdnormdens(z):
        return np.exp(-z**2 / 2) / np.sqrt(2 * np.pi)

    probability = trap2(stdnormdens, -1.3, -0.3)
    print("probability = {0:6.1f}%".format(probability * 100))
