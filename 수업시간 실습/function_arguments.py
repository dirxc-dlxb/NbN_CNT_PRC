"""출처: lecture 2_Python_practice1(코드수정), 11–12쪽."""

def profile(name, age, *language):
    print("이름 : {0}\t나이 : {1}\t".format(name, age), end=" ")
    for lang in language:
        print(lang, end=" ")
    print()


gun = 10


def checkpoint(soldiers):
    global gun
    gun = gun - soldiers
    print("[함수 내] 남은 총 : {0}".format(gun))


def checkpoint_ret(gun, soldiers):
    gun = gun - soldiers
    print("[함수 내] 남은 총 : {0}".format(gun))
    return gun


if __name__ == "__main__":
    profile("유재석", 20, "python", "Java", "C", "C++", "C#", "Javascript")
    profile("김태호", 25, "Kotlin", "Swift")
    print("전체 총 : {0}".format(gun))
    gun = checkpoint_ret(gun, 2)
    print("남은 총 : {0}".format(gun))
