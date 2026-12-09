"""응용 교안의 데이터 예제용 입력. 로컬 경로를 지정하거나 공개 원본을 읽는다."""

import argparse
from pathlib import Path
from urllib.request import urlopen

import numpy as np

REPOSITORY = "https://raw.githubusercontent.com/nicesw77/com_phys2024/main/"


def load_data(script, filename, *, delimiter=None, url=None, usecols=None):
    parser = argparse.ArgumentParser(description=f"{filename}로 교안의 예제를 실행합니다.")
    parser.add_argument("path", type=Path, nargs="?", help=f"로컬 {filename} 경로")
    path = parser.parse_args().path
    if path is None:
        for candidate in (Path.cwd() / filename, Path(script).resolve().with_name(filename)):
            if candidate.is_file():
                path = candidate
                break
    if path is not None:
        return np.loadtxt(path, delimiter=delimiter, usecols=usecols)
    with urlopen(url or REPOSITORY + filename, timeout=20) as response:
        return np.loadtxt(response, delimiter=delimiter, usecols=usecols)
