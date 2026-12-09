"""출처: lecture 3_Python_app1_add, 3–4쪽.

기존 실습의 import 예제를 별도 패키지와 함께 실행할 수 있도록 배치했다.
"""

import travel.thailand
from travel import vietnam
from travel.thailand import ThailandPackage

trip_to = travel.thailand.ThailandPackage()
trip_to.detail()

trip_to = ThailandPackage()
trip_to.detail()

trip_to = vietnam.VietnamPackage()
trip_to.detail()
