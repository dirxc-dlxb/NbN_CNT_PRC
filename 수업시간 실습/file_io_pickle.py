"""출처: lecture 2_Python_practice1(코드수정), 13, 15쪽.

교안의 쓰기와 읽기 예제를 함께 실행한다. 실습 파일은 임시 폴더에 만든다.
"""

import pickle
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as directory:
    folder = Path(directory)
    with (folder / "score.txt").open("w", encoding="utf-8") as score_file:
        print("수학 : 0", file=score_file)
        print("영어 : 50", file=score_file)
    with (folder / "score.txt").open("a", encoding="utf-8") as score_file:
        score_file.write("과학 : 80\n코딩 : 100")
    with (folder / "score.txt").open(encoding="utf-8") as score_file:
        for line in score_file.readlines():
            print(line)

    profile = {"이름": "박명수", "나이": 30, "취미": ["축구", "골프", "코딩"]}
    with (folder / "profile.pickle").open("wb") as profile_file:
        pickle.dump(profile, profile_file)
    with (folder / "profile.pickle").open("rb") as profile_file:
        print(pickle.load(profile_file))

    with (folder / "study.txt").open("w", encoding="utf-8") as study_file:
        study_file.write("파이썬을 열심히 공부하고 있어요")
    with (folder / "study.txt").open(encoding="utf-8") as study_file:
        print(study_file.read())
