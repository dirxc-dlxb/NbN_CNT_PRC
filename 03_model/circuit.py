"""NbN–CNT | KPS 2026 정적 등가회로. 총 인가전류 mA, 온도 K, 출력 A 및 V.
양의 증가 스윕에 대한 모델이다. 배열의 각 점은 서로 독립적이다.
"""
import numpy as np
from data_loader import load_resistance_data
from resistance import TEMPERATURES, get_all_resistances

# GPT 활용 기록 | 2026-12-07 | GPT 제안 후 사용자가 보낸 질문 원문
# 앞서 구현한 resistance.py의 get_all_resistances() 함수를 이용해서 NbN–CNT 초전도 네트워크의 등가회로를 구현하고 싶어.
#
# 회로는 두 개의 병렬 경로로 구성되어 있고, 상단은 Rc, Rb, Re가 직렬로 연결되어 있으며 하단은 Rd, Ra, Rf가 직렬로 연결되어 있어.
#
# Kirchhoff의 전류 법칙과 두 병렬 경로의 전압이 동일하다는 조건을 이용해서 각 경로에 흐르는 전류를 계산하고, I− 단자를 기준 전위 0 V로 설정해서 각 Node의 전위를 계산하려고 해.
#
# V1 = I_bottom × (Ra + Rf), V2 = I_bottom × Rf, V3 = I_top × (Rb + Re), V4 = I_top × Re로 정의하고, Vij = Vi − Vj를 이용해서 V12, V13, V14, V32, V24, V34를 계산해줘.
#
# 전류 분배, Node 전위 계산, 전극쌍 전압 계산을 각각 별도의 함수로 구성하고, 전체 계산을 한 번에 수행할 수 있는 함수도 만들어줘.
#
# 입력 전류는 mA 단위로 받고 내부 전압 계산에서는 A 단위로 변환해줘. numpy 배열을 이용한 계산도 가능하도록 구현하고, 기존 CSV의 전류 데이터를 이용해서 모든 온도 조건에서 Kirchhoff의 전류 법칙과 전압 법칙이 만족되는지 검증하는 코드도 포함해줘.
#
# 이후 Reservoir Computing 시뮬레이션에서 재사용할 수 있도록 circuit.py 파일로 작성해줘.

PAIRS = ("12", "13", "14", "32", "24", "34")


def calculate_branch_currents(current_mA, R):
    """입력은 mA와 저항 딕셔너리(Ω), 반환은 (상단 전류, 하단 전류) 단위 A."""
    # GPT 반영: mA를 A로 한 번만 바꾼다. 전류 분배의 분자에는 반대 경로 저항이 온다.
    current_A = np.asarray(current_mA, dtype=float) * 1e-3
    top = R["Rc"] + R["Rb"] + R["Re"]
    bottom = R["Rd"] + R["Ra"] + R["Rf"]
    D = top + bottom
    if not np.all(np.isfinite(D) & (D > 0)):
        raise ValueError("전류 분배를 결정하려면 모든 점에서 0 < D < ∞여야 합니다.")
    return current_A * (bottom / D), current_A * (top / D)


def calculate_node_voltages(I_top, I_bottom, R):
    """가지 전류(A)와 저항(Ω)으로 노드 전위(V)를 반환한다."""
    # GPT 반영: I−를 0 V로 두고 해당 노드에서 I−까지의 전압 강하를 합한다.
    return {
        "V1": I_bottom * (R["Ra"] + R["Rf"]),
        "V2": I_bottom * R["Rf"],
        "V3": I_top * (R["Rb"] + R["Re"]),
        "V4": I_top * R["Re"],
    }


def calculate_pair_voltages(nodes):
    """전극쌍의 방향을 유지한 여섯 전압차(V)."""
    # GPT 반영: V32는 V3 - V2이다. 음의 전압도 그대로 보존한다.
    return {"V" + i + j: nodes["V" + i] - nodes["V" + j] for i, j in PAIRS}


def solve_circuit(current_mA, temperature_K):
    """한 온도에서 스칼라 또는 배열 입력을 처리한다. 전압 키는 V1~V4와 V12 등이다."""
    # GPT 반영: 저항 조회에는 가지 전류 대신 CSV 정의에 맞는 총 인가전류를 쓴다.
    R = get_all_resistances(current_mA, temperature_K)
    it, ib = calculate_branch_currents(current_mA, R)
    nodes = calculate_node_voltages(it, ib, R)
    return {"I_top_A": it, "I_bottom_A": ib, "R_ohm": R,
            **nodes, **calculate_pair_voltages(nodes)}


def verify_circuit():
    """원본 전류 격자에서 검증한다. 허용치는 수치 연산용이며 계측 오차가 아니다."""
    # GPT 반영: 원본 전류 좌표를 그대로 쓰고, 검증용 저항은 CSV 열에서 직접 읽는다.
    data = load_resistance_data()
    x = data["Ra"]["I_mA"].to_numpy(dtype=float)
    current = x / 1000.0
    report = {}
    for temp in TEMPERATURES:
        s = solve_circuit(x, temp)
        it, ib = s["I_top_A"], s["I_bottom_A"]
        a, b, c, d, e, f = (data[k][f"{temp:g}K"].to_numpy(dtype=float)
                             for k in ("Ra", "Rb", "Rc", "Rd", "Re", "Rf"))
        kcl = it + ib - current
        kvl = it * (c+b+e) - ib * (d+a+f)

        # 전류 보존만으로는 전극 순서 오류를 잡을 수 없어 포스터의 전달저항 식과도 대조한다.
        numerators = {
            "V12": a*(b+c+e), "V13": c*(a+f)-d*(b+e),
            "V14": (a+f)*(b+c)-d*e, "V32": (a+d)*(b+e)-c*f,
            "V24": f*(b+c)-e*(a+d), "V34": b*(a+d+f),
        }
        D = a+b+c+d+e+f
        errors = {"KCL_A": kcl, "KVL_V": kvl}
        for key, num in numerators.items():
            errors[key] = s[key] - current * num / D
        maxima = {}
        for key, residual in errors.items():
            tol = 1e-15 if key == "KCL_A" else 1e-12
            bad = np.flatnonzero(~np.isfinite(residual) | (np.abs(residual) > tol))
            if bad.size:
                i = bad[0]
                raise AssertionError(f"{temp:g} K, {x[i]:g} mA, {key}: 잔차 {residual[i]:.4e}")
            maxima[key] = float(np.max(np.abs(residual)))
        report[temp] = maxima
        pair_max = max(maxima["V"+p] for p in PAIRS)
        print(f"{temp:g} K | KCL {maxima['KCL_A']:.3e} A | KVL {maxima['KVL_V']:.3e} V"
              f" | 6쌍 최대 편차 {pair_max:.3e} V")
    print(f"검증 통과 | {len(report)}개 온도 × {len(x)}개 전류점 | 6개 전압쌍")
    return report


if __name__ == "__main__":
    verify_circuit()
