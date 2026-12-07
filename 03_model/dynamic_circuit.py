"""NbN–CNT | 공통 1차 완화 가설. 시간상수는 실험에서 추출하지 않았다."""
# GPT 활용 기록: GPT 제안 후 사용자가 실제 입력한 질문 원문
# 앞서 구현한 resistance.py와 circuit.py를 이용해서 기존 NbN–CNT 등가회로에 시간 의존성을 추가하고 싶어.
#
# 기존 실험에서 추출한 Ra~Rf의 유효저항을 목표 저항으로 설정하고, 입력 전류가 변했을 때 실제 모델의 저항이 목표 저항으로 점차 접근하도록 first-order relaxation model을 적용하려고 해.
#
# numpy의 exp 함수를 이용해서 alpha = exp(-dt/tau)를 계산하고, 이전 저항값과 현재 목표 저항값을 이용해 R_new = alpha × R_old + (1-alpha) × R_target으로 업데이트해줘.
#
# 현재 실험 데이터에서는 시간상수를 직접 결정할 수 없으므로 dt/tau를 무차원 매개변수로 입력받고, 우선 여섯 개의 저항에 동일한 시간상수를 적용하고 싶어.
#
# 시간 순서에 따라 입력 전류가 변화하므로 for문을 이용해서 각 시점의 저항을 업데이트하고, 기존 circuit.py의 전류 분배, 노드 전위 및 전극쌍 전압 계산 함수를 재사용해서 출력 전압을 계산해줘.
#
# 초기 저항은 지정한 초기 전류에 해당하는 기존 유효저항으로 설정하고, 입력 전류가 측정 범위를 벗어나면 오류가 발생하도록 해줘.
#
# 시간에 따른 입력 전류, Ra~Rf, 두 경로의 전류, 각 노드의 전위 및 여섯 전극쌍의 출력 전압을 pandas DataFrame으로 반환하고 싶어.
#
# 기존 정적 등가회로와 비교할 수 있도록 relaxation을 적용하지 않는 조건도 추가해줘.
#
# 이후 Reservoir Computing 시뮬레이션에서 반복적으로 사용할 수 있도록 함수 형태로 구성하고, 파일명은 dynamic_circuit.py로 해줘.

import numpy as np
import pandas as pd
from resistance import get_all_resistances
from circuit import (calculate_branch_currents, calculate_node_voltages,
                     calculate_pair_voltages, solve_circuit)

NAMES = ("Ra", "Rb", "Rc", "Rd", "Re", "Rf")


def simulate_dynamic_circuit(current_mA, temperature_K, dt_over_tau, *,
                             initial_current_mA=None, relaxation=True):
    """한 온도에서 입력 구간당 한 행을 반환한다. Ra~Rf는 Ω, V로 시작하는 열은 V.

    매 호출마다 초기화한다. 준비 전류 생략 시 첫 입력을 사용한다.
    준비 상태는 t=0, 첫 출력은 첫 구간 끝이다. 정적 모드도 같은 시간축을 쓴다.
    양의 증가 스윕 표를 감소 입력에도 목표값으로 사용하는 것은 가설이다.
    """
    I = np.asarray(current_mA, dtype=float)
    if I.ndim != 1 or I.size == 0:
        raise ValueError("입력 전류는 비어 있지 않은 1차원 배열이어야 합니다.")
    if not isinstance(relaxation, (bool, np.bool_)):
        raise TypeError("relaxation은 True 또는 False로 지정하세요.")
    if not np.isscalar(dt_over_tau) or isinstance(dt_over_tau, (bool, np.bool_)):
        raise ValueError("dt_over_tau는 양의 실수 하나여야 합니다.")
    q = float(dt_over_tau)
    if not np.isfinite(q) or q <= 0:
        raise ValueError("dt_over_tau는 유한한 양수여야 합니다.")
    initial = I[0] if initial_current_mA is None else initial_current_mA
    if not np.isscalar(initial):
        raise ValueError("초기 전류는 하나만 지정하세요.")

    # GPT 반영: 총전류 기준으로 준비점과 전체 입력을 한 번에 조회한다.
    # 기존 resistance.py가 측정 범위, 유한성, 온도를 검사하고 CSV를 캐시한다.
    table = get_all_resistances(np.r_[float(initial), I], temperature_K)
    targets = np.column_stack([table[k] for k in NAMES])
    alpha = np.exp(-q) if relaxation else 0.0
    if relaxation:
        # GPT 반영: 1-alpha를 작은 q에서도 정확히 계산한다.
        # old + (1-alpha)*(target-old)는 요청한 가중합과 동치다.
        weight = -np.expm1(-q)
        old = targets[0].copy()
        history = np.empty_like(targets[1:])
        for n, target in enumerate(targets[1:]):
            old = old + weight * (target - old)
            history[n] = old
    else:
        # 정적 기준선에는 이전 상태가 섞이지 않는다.
        history = targets[1:]

    # GPT 반영: 시간 의존 루프 이후 각 행의 회로 계산은 배열로 일괄 수행한다.
    R = dict(zip(NAMES, history.T))
    top, bottom = calculate_branch_currents(I, R)
    nodes = calculate_node_voltages(top, bottom, R)
    pairs = calculate_pair_voltages(nodes)
    step = np.arange(1, I.size + 1)
    return pd.DataFrame({
        "step": step, "t_over_tau": step * q, "T_K": temperature_K,
        "I_mA": I, "initial_current_mA": float(initial), "dt_over_tau": q,
        "relaxation": relaxation, "alpha": alpha, **R,
        "I_top_A": top, "I_bottom_A": bottom, **nodes, **pairs
    })


def check_example():
    """로컬 실행용 계단 입력 예제. 파일 저장 없이 검증하고 두 출력을 비교한다."""
    I = np.repeat([0.2, 1.2, 0.6], 40)
    args = dict(current_mA=I, temperature_K=2.5, dt_over_tau=1.0,
                initial_current_mA=0.2)
    dynamic = simulate_dynamic_circuit(**args)
    static = simulate_dynamic_circuit(**args, relaxation=False)
    ref = solve_circuit(I, 2.5)
    for key, values in {**ref, **ref["R_ohm"]}.items():
        if key != "R_ohm":
            np.testing.assert_allclose(static[key], values, rtol=1e-12, atol=1e-14)
    for df in (dynamic, static):
        it, ib = df.I_top_A, df.I_bottom_A
        np.testing.assert_allclose(it + ib, I * 1e-3, atol=1e-15, rtol=1e-12)
        np.testing.assert_allclose(it * (df.Rc + df.Rb + df.Re),
                                   ib * (df.Rd + df.Ra + df.Rf), atol=1e-13, rtol=1e-12)
    # 일정 입력에서의 해를 이용해 구간 경계와 초기화도 검증한다.
    for k in NAMES:
        for start in (40, 80):
            goal = static[k].iloc[start]
            exact = goal + (dynamic[k].iloc[start-1] - goal) * np.exp(-np.arange(1, 41))
            np.testing.assert_allclose(dynamic[k].iloc[start:start+40], exact,
                                       atol=1e-12, rtol=1e-12)
    out = dynamic[["step", "I_mA", "Ra", "V32"]].copy()
    out["V32_static"] = static.V32
    print(out.iloc[[0, 39, 40, 41, 79, 80, 81, 119]].to_string(index=False))
    print("예제 검증 통과 | 정적 회로 일치 · KCL · KVL · 상승/하강 완화 해")


if __name__ == "__main__":
    check_example()
