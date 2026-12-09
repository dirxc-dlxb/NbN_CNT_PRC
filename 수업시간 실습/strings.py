"""출처: lecture 2_Python_practice1(코드수정), 5쪽."""

sentence = "나는 소년입니다"
print(sentence)

sentence2 = """나는 소년이고,
파이썬은 쉬워요"""
print(sentence2)

python = "Python is Amazing"
print(python.lower())
print(python.upper())
print(python[0].isupper())
print(len(python))
print(python.replace("Python", "Sang Wook"))

index = python.index("n")
print(index)
index = python.index("n", index + 1)
print(index)
print(python.find("n"))
print(python.find("Java"))

# 교안의 index("Java") 예외를 출력한 뒤 count 예제까지 실행한다.
try:
    print(python.index("Java"))
except ValueError as error:
    print(error)
print(python.count("n"))
