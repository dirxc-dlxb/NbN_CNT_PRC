from scipy import stats

# 표준정규분포: P(Z <= 0.32)
probability = stats.norm(0, 1).cdf(0.32)
print(f"P(Z <= 0.32) = {probability:.10f}")

# 위 확률에 해당하는 Z값
z = stats.norm(0, 1).ppf(probability)
print(f"Z = {z:.2f}")

# 평균 100, 표준편차 10인 정규분포
mu = 100
sigma = 10

a = 75
b = 95

# x=95에서의 확률밀도
f = stats.norm.pdf(b, loc=mu, scale=sigma)
print(f"normal density = {f:.4f}")

# P(75 <= X <= 95)
cp1 = stats.norm.cdf(b, loc=mu, scale=sigma)
cp2 = stats.norm.cdf(a, loc=mu, scale=sigma)

p = cp1 - cp2
print(f"probability = {p * 100:.1f}%")