"""출처: lecture 2_Python_practice1(코드수정), 17쪽."""

class Animal:
    def __init__(self, name, sound):
        self.name = name
        self.sound = sound

    def make_sound(self):
        print("{0} makes a {1} sound".format(self.name, self.sound))


class Dog(Animal):
    def __init__(self, name, sound, breed):
        Animal.__init__(self, name, sound)
        self.breed = breed

    def info(self):
        print("{0} is a {1} and it barks.".format(self.name, self.breed))


class Cat(Animal):
    def __init__(self, name, sound, color):
        Animal.__init__(self, name, sound)
        self.color = color

    def info(self):
        print(f"{self.name} is a {self.color} cat and it meows.")


if __name__ == "__main__":
    dog = Dog("Buddy", "bark", "Golden Retriever")
    cat = Cat("Whiskers", "meow", "black")
    dog.make_sound()
    dog.info()
    cat.make_sound()
    cat.info()
