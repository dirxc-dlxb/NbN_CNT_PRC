"""출처: lecture 3_Python_app2, 3쪽."""

import matplotlib.pyplot as plt

from lecture_data import load_data

data = load_data(__file__, "hist.csv")
plt.hist(data, bins=40, color="k")
plt.xlim(0, 12)
plt.title("Energy Spectrum")
plt.xlabel("Energy (keV)")
plt.ylabel("Intensity #")
plt.grid()
plt.show()
