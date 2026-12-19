# Probability and distributions

Probability helpers implement common rules and probability mass/density functions with standard-library mathematics.

```python
from mathforge.statistics.probability import bayes_theorem, binomial_pmf, normal_cdf

print(bayes_theorem(0.01, 0.9, 0.1))
print(binomial_pmf(2, 4, 0.5))
print(normal_cdf(0.0))
```

The binomial PMF is \(\binom{n}{k}p^k(1-p)^{n-k}\). Inputs interpreted as probabilities must be in the closed interval from zero to one; rate, scale, and standard-deviation parameters have their own positivity constraints. `RandomGenerator(seed=...)` offers reproducible sampling through a local generator.
