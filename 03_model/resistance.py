"""STEP 1-4. 양의 증가 스윕에서 총 인가전류(mA), 온도(K) → 유효저항(Ω)."""
from functools import lru_cache
import numpy as np
from data_loader import load_resistance_data, NAMES

# GPT 활용 기록 | 2026-12-06 | GPT가 제안한 초안을 바탕으로 사용자가 보낸 질문 원문
# 앞서 구현한 data_loader.py를 이용해서 불러온 Ra~Rf 데이터를 바탕으로 전류와 온도를 입력하면 해당하는 유효저항을 반환하는 함수를 만들고 싶어.
#
# 현재 데이터는 전류가 0.01 mA 간격으로 저장되어 있는데, 이후 시뮬레이션에서 임의의 전류를 입력할 수 있도록 numpy의 interp를 이용해서 선형 보간을 적용하려고 해.
#
# 온도는 기존 2~6 K의 0.5 K 간격 조건만 사용하고, 전류에 대해서만 보간해줘. 데이터 범위를 벗어나는 전류가 입력되면 외삽하지 않고 오류가 발생하도록 처리하고 싶어.
#
# 하나의 저항값을 반환하는 함수와 Ra~Rf를 한 번에 dictionary 형태로 반환하는 함수를 각각 구현해줘. 이후 반복적인 회로 계산에 사용할 예정이므로 함수를 호출할 때마다 CSV 파일을 다시 읽지 않도록 구성해줘.
#
# 또한 원본 데이터 지점에서 보간 결과가 기존 저항값과 일치하는지 확인하는 검증 코드도 포함해줘. 파일명은 resistance.py로 해줘.

TEMPERATURES = tuple(i / 2 for i in range(4, 13))


# GPT 반영: 첫 조회 때만 검증된 표를 읽고 같은 실행 중에는 메모리에서 재사용한다.
@lru_cache(maxsize=1)
def _tables():
    return load_resistance_data()


def get_resistance(name, current_mA, temperature_K):
    """온도 하나에 대해 전류 하나 또는 배열을 받아 float 또는 같은 모양의 배열을 반환한다."""
    if name not in NAMES:
        raise ValueError(f"저항 이름은 {NAMES} 중 하나여야 합니다.")
    if not np.isscalar(temperature_K) or temperature_K not in TEMPERATURES:
        raise ValueError(f"온도는 {TEMPERATURES} K 중 하나를 숫자로 입력하세요.")

    # GPT 반영: 온도는 열을 선택할 때만 사용한다. 2.0은 '2K', 2.5는 '2.5K'에 대응한다.
    table = _tables()[name]
    x = table["I_mA"].to_numpy(dtype=float)
    y = table[f"{temperature_K:g}K"].to_numpy(dtype=float)
    current = np.asarray(current_mA, dtype=float)

    # np.interp는 범위 밖에서 기본적으로 끝값을 반환하므로 호출 전에 차단한다.
    invalid = ~np.isfinite(current) | (current < x[0]) | (current > x[-1])
    if np.any(invalid):
        bad = current[invalid][0]
        raise ValueError(f"입력 전류 {bad} mA가 유효 범위 [{x[0]}, {x[-1]}] mA를 벗어났습니다.")

    result = np.interp(current, x, y)
    return float(result) if current.ndim == 0 else result


# GPT 반영: 여섯 저항에 같은 총 인가전류와 온도를 적용한다. 가지 전류를 넣지 않는다.
def get_all_resistances(current_mA, temperature_K):
    """Ra~Rf를 이름으로 조회할 수 있는 딕셔너리로 반환한다."""
    return {name: get_resistance(name, current_mA, temperature_K) for name in NAMES}


def verify_original_points():
    """모든 원본 좌표의 재현 여부를 검사한다. 중간점의 물리적 정확도와는 별개다."""
    tables = _tables()
    x = tables["Ra"]["I_mA"].to_numpy(dtype=float)
    count = 0
    # GPT 반영: 원본 열 순서대로 정답을 읽어 온도 선택과 저항별 매핑도 검사한다.
    for col, temp in enumerate(TEMPERATURES, start=1):
        results = get_all_resistances(x, temp)
        for name, table in tables.items():
            expected = table.iloc[:, col].to_numpy(dtype=float)
            actual = results[name]
            np.testing.assert_array_equal(actual, expected, err_msg=f"{name}, {temp:g} K")
            count += expected.size
        print(f"{temp:g} K | Ra~Rf 각 {x.size}점 일치")
    print(f"원본 지점 검증 통과 | 총 {count:,}개 | 최대 절대오차 0 Ω")


if __name__ == "__main__":
    verify_original_points()
