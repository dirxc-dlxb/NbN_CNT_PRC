"""출처: lecture 3_Python_app2, 5쪽."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

size = 100000
df = pd.DataFrame({
    "x": np.random.normal(size=size),
    "y": np.random.normal(size=size),
})
plt.hist2d(df["x"], df["y"], bins=(100, 100), cmap=plt.cm.jet)
plt.title("2D Histogram")
plt.show()
