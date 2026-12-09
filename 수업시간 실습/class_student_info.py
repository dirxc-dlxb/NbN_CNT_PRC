"""출처: lecture 2_Python_practice1(코드수정), 16쪽."""

class Student:
    def __init__(self, name, age, location):
        self.name = name
        self.age = age
        self.location = location

    def __str__(self):
        return "Name: {0}, Age: {1}, Location: {2}".format(
            self.name, self.age, self.location
        )


class Classroom:
    def __init__(self, *students_info):
        self.students = []
        for info in students_info:
            self.add_student(*info)

    def add_student(self, name, age, location):
        self.students.append(Student(name, age, location))

    def list_students(self):
        for student in self.students:
            print(student)


if __name__ == "__main__":
    classroom1 = Classroom(("이상욱", 47, "서울"), ("홍길동", 16, "부산"), ("김철수", 15, "대구"))
    classroom1.list_students()
    classroom2 = Classroom(("박영희", 17, "인천"), ("최민수", 16, "광주"), ("이미호", 18, "대전"))
    classroom2.list_students()
