"""STEP 1-6A | 0 T, 양의 증가 스윕. 키는 실제 전압 방향, 전류 mA, 전압 V.
반환값은 원본 극성을 유지한다. 부호 진단은 표를 변경하지 않는다.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from data_loader import DATA_DIR, COLUMNS, load_resistance_data

# GPT 활용 기록 | 2026-12-07 | GPT 제안 후 사용자가 보낸 질문 원문
# 기존 실험 데이터를 Python으로 불러와서 앞서 구현한 등가회로 모델의 계산 결과와 비교하고 싶어.
#
# 실험 데이터는 02_data/raw/정리 폴더에 저장되어 있고, 각 전극쌍에 대해 0~9 T의 데이터가 별도 파일로 존재해. 이번에는 0 T 데이터만 사용하려고 해.
#
# 파일은 확장자가 없는 tab으로 구분된 데이터이고, 첫 번째 열은 전류(A), 두 번째 열부터 열 번째 열까지는 2~6 K의 0.5 K 간격에 해당하는 전압(V)이야.
#
# pandas의 read_csv를 이용해서 데이터를 불러오고, 전류가 0 → +3 → 0 → −3 → 0 mA 순서로 변화하므로 이 중에서 양의 전류 증가 구간만 추출하고 싶어.
#
# 기존 Ra~Rf 데이터와 비교할 수 있도록 전류를 mA 단위로 변환하고, 0.01~3.00 mA 범위의 300개 데이터만 선택해줘. 기존 저항 데이터와 전류축이 일치하는지도 확인해줘.
#
# 각 전극쌍의 데이터를 dictionary 형태로 저장하고, 전극쌍별 전압 방향을 확인할 수 있도록 전위차 합 관계에 대한 검증 기능도 추가해줘. 24 pair는 별도로 제공한 수정 데이터를 그대로 사용해줘.
#
# 이후 다른 Python 파일에서도 호출할 수 있도록 experimental_loader.py 파일로 구현해줘.

FILE_PAIRS = ("12", "13", "14", "23", "24", "34")
ATOL_MA = 1e-9  # 단위 변환의 부동소수점 차이만 허용


# GPT 오류 수정 기록: 사용자가 보낸 실행 오류 원문 일부
# FileNotFoundError: 필수 0 T 파일이 없습니다: ...정리\NbN-CNT 03_A 12 pair 0.0 T
# 반영: 한 경로를 가정하지 않고 같은 폴더의 여섯 파일을 검증한다. ZIP도 직접 읽는다.
from zipfile import ZipFile
from io import BytesIO


def _select(entries):
    """같은 기준 폴더에서 여섯 쌍을 찾는다. 24는 지정 하위 폴더에서만 선택한다."""
    groups = {}
    for path, source in entries:
        for pair in FILE_PAIRS:
            name = f"NbN-CNT 03_A {pair} pair 0.0 T"
            if path.name not in (name, name + ".txt"):
                continue
            base = path.parent
            if pair == "24":
                if base.name != "24pair 뒤집은거":
                    continue
                base = base.parent
            group = groups.setdefault(base, {})
            if pair in group:
                raise ValueError(f"{base}: {pair} 파일이 중복됩니다. 한 세트만 지정하세요.")
            group[pair] = source
    full = [(k,v) for k,v in groups.items() if len(v) == len(FILE_PAIRS)]
    if len(full) > 1:
        raise ValueError(f"여러 세트가 있습니다. data_dir로 한 폴더를 지정하세요: {list(groups)}")
    return full[0] if full else (None, None)


def _zip_name(info):
    name = info.filename
    if not info.flag_bits & 0x800:
        try:
            name = name.encode("cp437").decode("cp949")
        except UnicodeError:
            pass
    return Path(name.replace(chr(92), "/"))


def _load_source(location, reference):
    location = Path(location)
    if location.is_dir():
        base, files = _select((p,p) for p in location.rglob("*") if p.is_file())
        if files:
            print("입력 폴더:", base)
            return {p: _read_sweep(files[p], reference) for p in FILE_PAIRS}
        archives = list(location.rglob("정리*.zip"))
    else:
        archives = [location] if location.is_file() else []
    if len(archives) > 1:
        raise ValueError(f"ZIP이 여러 개입니다. data_dir로 하나를 지정하세요: {archives}")
    if archives:
        with ZipFile(archives[0]) as z:
            base, files = _select((_zip_name(i),i) for i in z.infolist() if not i.is_dir())
            if files:
                print("입력 ZIP:", archives[0], "| 내부 폴더:", base)
                result = {}
                for pair in FILE_PAIRS:
                    stream = BytesIO(z.read(files[pair]))
                    stream.name = _zip_name(files[pair]).name
                    result[pair] = _read_sweep(stream, reference)
                return result
    raise FileNotFoundError(f"{location}에서 완전한 0 T 세트를 찾지 못했습니다. "
                            "원본 정리.zip을 02_data/raw에 넣거나 --source로 ZIP 경로를 지정하세요.")


def _read_sweep(path, reference):
    df = pd.read_csv(path, sep="\t", header=None, dtype=float, encoding="utf-8-sig")
    if df.shape[1] != len(COLUMNS):
        raise ValueError(f"{path.name}: 열 수 {df.shape[1]}, 예상 10")
    df.columns = COLUMNS
    # GPT 반영: 전류 열만 A에서 mA로 바꾼다. 시작 부분의 중복 0은 제외한다.
    x = df["I_mA"].to_numpy() * 1000.0
    peaks = np.flatnonzero(np.isclose(x, 3.0, atol=ATOL_MA, rtol=0))
    if not peaks.size:
        raise ValueError(f"{path.name}: +3 mA 도달점이 없습니다.")
    stop = int(peaks[0]) + 1
    zeros = np.flatnonzero(np.abs(x[:stop]) <= ATOL_MA)
    if not zeros.size or zeros[-1] + 1 != zeros.size:
        raise ValueError(f"{path.name}: 최초 0 mA 시작 구간을 확인하세요.")
    start = int(zeros[-1]) + 1
    # 전류 값으로만 필터링하면 감소 구간도 포함된다. 첫 양의 피크에서 자른다.
    current = x[start:stop]
    if current.size != 300 or not np.all(np.diff(current) > 0):
        raise ValueError(f"{path.name}: 증가 구간 {current.size}행, 300개 단조 증가점 필요")
    mismatch = ~np.isclose(current, reference, atol=ATOL_MA, rtol=0)
    if mismatch.any():
        i = np.flatnonzero(mismatch)[0]
        raise ValueError(f"{path.name}: 원본 {start+i+1}행 {current[i]} mA, 저항표 {reference[i]} mA")
    out = df.iloc[start:stop].copy().reset_index(drop=True)
    out["I_mA"] = reference.copy()  # 대조 후 같은 좌표로 통일해 경계 반올림을 방지
    if not np.isfinite(out.to_numpy()).all():
        raise ValueError(f"{path.name}: 증가 구간에 결측값 또는 무한대가 있습니다.")
    return out


def load_experimental_data(data_dir=DATA_DIR, resistance_dir=DATA_DIR):
    """{'12': DataFrame, ..., '34': DataFrame}. 열은 I_mA와 2K~6K 전압(V)."""
    # 기존 로더가 여섯 저항표의 축 일치를 먼저 확인하므로 Ra를 공통 기준으로 쓴다.
    reference = load_resistance_data(resistance_dir)["Ra"]["I_mA"].to_numpy(dtype=float)
    if reference.size != 300 or not np.allclose(reference, np.arange(1, 301)/100,
                                                 atol=ATOL_MA, rtol=0):
        raise ValueError("저항표의 0.01~3.00 mA, 0.01 mA 간격을 확인하세요.")
    # GPT 반영: 실제 측정 방향을 묻는 질문에 사용자가 “맞아”라고 확인했다.
    # 23 파일은 V3 - V2를 저장하므로 키만 32로 바꾸고 전압값은 유지한다.
    raw = _load_source(data_dir, reference)
    return {("32" if p == "23" else p): raw[p] for p in FILE_PAIRS}


def check_voltage_directions(data):
    """온도별 네 삼각형의 잔차(V)와 한 쌍씩 반전한 가설의 RMSE를 반환한다."""
    # GPT 반영: Vij + Vjk - Vik = 0. 원본은 유지하고 비교용 잔차만 계산한다.
    # 한 쌍 반전은 진단용 가설이다. 모든 부호의 동시 반전은 이 관계로 구분할 수 없다.
    rows = []
    relations = [
        ("V12-V32-V13", "12", "32", "13", 1, -1),
        ("V12+V24-V14", "12", "24", "14", 1, 1),
        ("V13+V34-V14", "13", "34", "14", 1, 1),
        ("-V32+V34-V24", "32", "34", "24", -1, 1),
    ]
    for label, a, b, c, sa, sb in relations:
        for col in COLUMNS[1:]:
            terms = {a: sa*data[a][col].to_numpy(), b: sb*data[b][col].to_numpy(),
                     c: -data[c][col].to_numpy()}
            residual = terms[a] + terms[b] + terms[c]
            for candidate in ("original", a, b, c):
                # 한 항의 부호를 바꾼 합은 원래 합에서 해당 항을 두 번 뺀 값이다.
                diff = residual if candidate == "original" else residual - 2*terms[candidate]
                rows.append(dict(relation=label, T_K=float(col[:-1]),
                                 flipped_pair=candidate, RMSE_V=np.sqrt(np.mean(diff**2)),
                                 MaxAbs_V=np.max(np.abs(diff))))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DATA_DIR, help="정리.zip 또는 압축 해제 폴더")
    tables = load_experimental_data(parser.parse_args().source)
    print("전류축 일치 | 0 T | 6쌍 × 300점 × 9개 온도 | 0.01~3.00 mA")
    checks = check_voltage_directions(tables)
    output = Path(__file__).resolve().parents[1] / "06_analysis" / "voltage_direction_checks_V32.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    checks.to_csv(output, index=False, encoding="utf-8-sig")
    print("V32 기준 온도별 RMSE 중 최댓값 (V)")
    original = checks[checks.flipped_pair == "original"]
    print(original.groupby("relation").RMSE_V.max().to_string(float_format="%.6e"))
    print("부호 자동 변경 없음 | 온도별 진단표:", output)
