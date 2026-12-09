"""출처: lecture 2_Python_basic1, 8쪽. 탭 구분 데이터의 첫 10행 보기.

같은 데이터를 제공하는 Stanford ESL 자료를 기본값으로 사용한다.
탭 구분 로컬 파일이 있으면 python pandas_read_table.py prostate_dataset.txt로 읽는다.
"""

import argparse
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("path", nargs="?", type=Path)
args = parser.parse_args()

local_path = Path(__file__).with_name("prostate_dataset.txt")
if args.path is not None:
    raw_data = pd.read_csv(args.path, delimiter="\t")
elif local_path.is_file():
    raw_data = pd.read_csv(local_path, delimiter="\t")
else:
    url = "https://web.stanford.edu/~hastie/ElemStatLearn/datasets/prostate.data"
    with urlopen(url, timeout=20) as response:
        raw_data = pd.read_csv(response, delimiter="\t")
print(raw_data.head(10))
