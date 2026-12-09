"""출처: lecture 3_Python_app1_add, 23–24쪽의 과제.

기상자료개방포털 ASOS 일자료에서 서울(108), 2026-09-01~2026-09-30의 CSV를 받는다.
https://data.kma.go.kr/data/grnd/selectAsosRltmList.do?pgmNo=36
사용법: python seoul_temperature.py 경로.csv
"""

import argparse

import matplotlib.pyplot as plt
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("path", help="기상청 ASOS 일자료 CSV")
args = parser.parse_args()

try:
    data = pd.read_csv(args.path, encoding="utf-8-sig")
except UnicodeDecodeError:
    data = pd.read_csv(args.path, encoding="cp949")

data.columns = data.columns.str.strip()
dates = pd.to_datetime(data["일시"], errors="coerce")
temperature = pd.to_numeric(data["평균기온(°C)"], errors="coerce")
seoul = data["지점"].astype(str).str.strip().eq("108")
september = (dates >= "2026-09-01") & (dates < "2026-10-01")
daily = pd.Series(temperature[seoul & september].to_numpy(), index=dates[seoul & september])
daily = daily.dropna().sort_index()
if daily.empty:
    parser.error("서울(108)의 2026년 9월 일평균기온 자료가 CSV에 없습니다.")

print(f"2026년 9월 서울 일평균기온의 평균 ({len(daily)}일): {daily.mean():.2f} °C")
plt.plot(daily.index, daily, marker="o")
plt.xlabel("Date")
plt.ylabel("Daily mean temperature (°C)")
plt.title("Seoul ASOS (108), September 2026")
plt.gcf().autofmt_xdate()
plt.grid(True)
plt.show()
