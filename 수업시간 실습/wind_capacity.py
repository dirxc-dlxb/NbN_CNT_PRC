"""출처: lecture 3_Python_app2, 4쪽의 과제. 2021년 국가별 풍력발전 용량."""

import matplotlib.pyplot as plt

countries = ["China", "US", "Germany", "India", "Spain", "UK", "France", "Brazil", "Canada", "Italy"]
capacity = [221.0, 96.4, 59.3, 35.0, 23.0, 21.7, 15.3, 14.5, 12.8, 10.0]
plt.bar(countries, capacity)
plt.xticks(rotation=40, ha="right")
plt.ylabel("Capacity (GW)")
plt.title("Wind power capacity by country, 2021")
plt.tight_layout()
plt.show()
