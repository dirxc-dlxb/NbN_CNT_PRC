"""출처: lecture 2_Python_basic1, 7쪽. 스칼라와 벡터를 ndarray로 생성."""

import numpy as np

num = np.array(3)
print("num →", num)
print(type(num))

real = np.array(1.0)
print("real →", real)
print(type(real))

string = np.array("data")
print("string →", string)
print(type(string))

arr = np.array([1, 2, 3])
print("arr →", arr)
print(type(arr))
