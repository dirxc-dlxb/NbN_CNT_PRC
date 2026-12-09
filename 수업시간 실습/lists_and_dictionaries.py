"""출처: lecture 2_Python_practice1(코드수정), 6쪽."""

subway = [10, 20, 30]
print(subway)
subway = ["유재석", "조세호", "박명수"]
print(subway)
print(subway.index("조세호"))
subway.append("하하")
print(subway)
subway.insert(1, "정형돈")
print(subway)

cabinet = {3: "유재석", 100: "김태호"}
print(cabinet[3], cabinet[100], cabinet.get(3))
print(cabinet.get(5))
cabinet = {"A-3": "유재석", "B-100": "김태호"}
print(cabinet["A-3"])
print(cabinet["B-100"])
print(cabinet)
cabinet["A-3"] = "김종국"
cabinet["C-20"] = "조세호"
print(cabinet)
