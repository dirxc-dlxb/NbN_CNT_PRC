"""출처: lecture 2_Python_practice1(코드수정), 7쪽."""

my_set = {1, 2, 3, 3, 3}
print(my_set)
java = {"유재석", "김태호", "양세형"}
python = set(["유재석", "박명수"])
print(java & python)
print(java.intersection(python))
print(java | python)
print(java.union(python))
print(java - python)
print(java.difference(python))

python.add("김태호")
print(python)
java.remove("김태호")
print(java)

menu = {"커피", "우유", "주스"}
print(menu, type(menu))
menu = list(menu)
print(menu, type(menu))
menu = tuple(menu)
print(menu, type(menu))
menu = set(menu)
print(menu, type(menu))
