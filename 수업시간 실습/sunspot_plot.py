"""출처: lecture 3_Python_app1_add, 18쪽. 데이터 제공: WDC-SILSO, Royal Observatory of Belgium."""

import matplotlib.pyplot as plt

from lecture_data import load_data

year, nspots = load_data(
    __file__,
    "SN_y_tot_V2.0.csv",
    delimiter=";",
    url="https://www.sidc.be/SILSO/DATA/SN_y_tot_V2.0.csv",
    usecols=(0, 1),
).T
plt.plot(year, nspots)
plt.xlabel("Year")
plt.ylabel("Yearly mean total sunspot number")
plt.show()
