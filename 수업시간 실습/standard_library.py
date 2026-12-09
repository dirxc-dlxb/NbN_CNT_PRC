"""출처: lecture 3_Python_app1_add, 9쪽. glob, os, time, datetime."""

import datetime
import glob
import os
import time
from tempfile import TemporaryDirectory

print(glob.glob("*.py"))
print(os.getcwd())
with TemporaryDirectory() as directory:
    folder = os.path.join(directory, "sample_dir")
    os.makedirs(folder)
    print(os.listdir(directory))
    os.rmdir(folder)

print(time.localtime())
print(time.strftime("%Y-%m-%d %H:%M:%S"))

today = datetime.date.today()
td = datetime.timedelta(days=100)
print("우리가 만난지 100일은", today + td)
