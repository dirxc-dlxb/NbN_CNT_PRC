"""출처: lecture 2_Python_practice1(코드수정), 13–14쪽.

셸에서 > result.txt로 표준출력을, 2> error.txt로 표준에러를 저장할 수 있다.
"""

import sys

print("Phthon", "Java", sep=", ", end="?")
print("무엇이 더 재미있을까요?")
scores = {"수학": 0, "영어": 50, "코딩": 100}
for subject, score in scores.items():
    print(subject.ljust(8), str(score).rjust(4), sep=":")
for num in range(1, 21):
    print("대기번호 : " + str(num).zfill(3))
answer = 10
print(type(answer))

print("Phthon", "Java", file=sys.stdout)
print("Phthon1", "Java1", file=sys.stderr)
print("계산 결과: 10", file=sys.stdout)
print("Warning: 데이터가 부족합니다.", file=sys.stderr)
print("이건 stdout 출력입니다.", file=sys.stdout)
print("이건 stderr 출력입니다.", file=sys.stderr)
