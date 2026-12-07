"""STEP 1-1 | Ra~Rf 유효저항 CSV 로딩과 검증. 전류축은 원본 mA 그대로 유지."""
from pathlib import Path

import numpy as np
import pandas as pd

# GPT 활용 기록 | 2026-12-06 | 앞선 예제와 GPT가 제안한 질문을 바탕으로 한 후속 요청
# 실제 질문 원문
# Ra부터 Rf까지 총 6개의 CSV 파일에 전류와 온도에 따른 유효저항 데이터가 저장되어 있어. 각 파일의 첫 번째 열은 전류(mA), 나머지 열은 2 K부터 6 K까지 0.5 K 간격의 온도별 저항값이야.
#
# pandas의 read_csv를 이용해서 데이터를 불러오고, for문을 사용해서 각 저항 데이터를 하나의 dictionary에 저장하려고 해.
#
# 이후 등가회로 계산에 사용해야 하므로 모든 파일의 전류축이 동일한지 확인하고, 결측값이나 음의 저항값이 존재하는지도 검사하고 싶어.
#
# 나중에 다른 Python 파일에서도 호출할 수 있도록 함수 형태로 구현하고 싶어. 파일 경로 설정과 데이터 검증 부분을 포함해서 구성해줘.

# GPT 답변 반영: 실행 터미널 위치와 무관하게 이 파일을 기준으로 원본 폴더를 찾는다.
DATA_DIR = Path(__file__).resolve().parents[1] / "02_data" / "raw"
NAMES = ("Ra", "Rb", "Rc", "Rd", "Re", "Rf")
COLUMNS = ["I_mA", "2K", "2.5K", "3K", "3.5K", "4K", "4.5K", "5K", "5.5K", "6K"]


def _validate(df, name):
    """열 구성과 수치를 검사하고 숫자형 DataFrame을 반환한다."""
    if list(df.columns) != COLUMNS or not isinstance(df.index, pd.RangeIndex):
        raise ValueError(f"{name}: 열 이름, 순서 또는 열 개수 확인. 예상 열 {COLUMNS}")
    if df.empty:
        raise ValueError(f"{name}: 데이터 행이 없습니다.")

    # GPT 답변 반영: 숫자로 바꿀 수 없는 셀을 NaN으로 표시한 뒤 위치를 알려준다.
    # 결측값을 0으로 채우면 초전도 상태로 오인할 수 있으므로 자동 보정하지 않는다.
    df = df.apply(pd.to_numeric, errors="coerce")
    values = df.to_numpy(dtype=float)
    invalid = ~np.isfinite(values)
    if invalid.any():
        row, col = np.argwhere(invalid)[0]
        raise ValueError(f"{name}: 데이터 {row+1}행 {COLUMNS[col]}에 결측값, 문자 또는 무한대")

    # GPT 답변 반영: 비음수 조건은 저항 열에만 적용하며 0 Ω은 허용한다.
    negative = values[:, 1:] < 0
    if negative.any():
        row, col = np.argwhere(negative)[0]
        raise ValueError(f"{name}: 데이터 {row+1}행 {COLUMNS[col+1]}에 음의 저항 {values[row,col+1]} Ω")

    # 이번 CSV는 증가하는 단일 전류축을 전제로 한다. 왕복 스윕에는 별도 처리가 필요하다.
    if np.any(np.diff(values[:, 0]) <= 0):
        raise ValueError(f"{name}: I_mA에 중복 또는 감소 구간이 있습니다.")
    return df


def load_resistance_data(data_dir=DATA_DIR):
    """Ra~Rf를 검사한 뒤 {저항 이름: DataFrame}을 반환한다. 다른 폴더도 지정 가능."""
    data = {}
    for name in NAMES:
        path = Path(data_dir) / f"{name}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"CSV 파일을 찾을 수 없습니다. {path}")
        try:
            df = pd.read_csv(path, encoding="utf-8-sig", skip_blank_lines=False)
        except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
            raise ValueError(f"{path.name}: CSV 형식이나 빈 파일 여부를 확인하세요.") from exc
        df = _validate(df, name)

        # GPT 답변 반영: Ra와 행 수를 먼저 비교한 뒤 각 행의 전류를 정확히 대조한다.
        # 자동 정렬이나 보간으로 서로 다른 작동점이 섞이는 것을 방지한다.
        if name != "Ra":
            ref = data["Ra"]["I_mA"].to_numpy()
            current = df["I_mA"].to_numpy()
            if len(current) != len(ref):
                raise ValueError(f"{name}: {len(current)}행, Ra: {len(ref)}행으로 길이가 다릅니다.")
            mismatch = np.flatnonzero(current != ref)
            if mismatch.size:
                i = mismatch[0]
                raise ValueError(f"데이터 {i+1}행 전류 불일치. Ra={ref[i]} mA, {name}={current[i]} mA")
        data[name] = df
    return data


# GPT 답변 반영: 다른 모듈에서 import할 때는 파일을 읽거나 출력하지 않는다.
if __name__ == "__main__":
    tables = load_resistance_data()
    for name, table in tables.items():
        print(f"{name}: {len(table)}행, 온도 {len(table.columns)-1}개")
    print("검증 통과. 여섯 파일의 전류축이 일치합니다.")
    print(tables["Ra"].head())
