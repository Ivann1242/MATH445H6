import numpy as np
import pandas as pd
import math
import matplotlib.pyplot as plt

p0 = 2/3         
N = 100           
trials = 10000    
epsilon_values = np.round(np.arange(0.50, 0.90 + 0.0001, 0.025), 3)

rng = np.random.default_rng(1)
counts_zero = rng.binomial(N, p0, size=trials)  
hat_p0 = counts_zero / N                       


df = pd.DataFrame({'epsilon': epsilon_values})


df['P_emp'] = df['epsilon'].apply(lambda eps: np.mean(hat_p0 <= eps))

df['empirical_rate_bits'] = -(1/N) * np.log2(df['P_emp'])

def KL_bits(q, p):
    term1 = 0 if q == 0 else q * math.log2(q / p)
    term2 = 0 if q == 1 else (1 - q) * math.log2((1 - q) / (1 - p))
    return term1 + term2

df['theoretical_rate_bits'] = df['epsilon'].apply(
    lambda eps: 0 if eps >= p0 else KL_bits(eps, p0)
)

print(df.head())  

plt.figure(figsize=(6,4))
plt.plot(df['epsilon'], df['empirical_rate_bits'], marker='o', label='-(1/N) log₂ P')
plt.plot(df['epsilon'], df['theoretical_rate_bits'], marker='x', label='min D(q||p)')
plt.xlabel('ε  (constraint: q(0) ≤ ε)')
plt.ylabel('Rate  (bits)')
plt.title('Large Deviation Rate vs ε  (N=100, trials=10,000, seed=1)')
plt.legend()
plt.tight_layout()
plt.show()
