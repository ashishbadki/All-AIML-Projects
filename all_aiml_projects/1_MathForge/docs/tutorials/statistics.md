# Statistics and inference

Descriptive statistics summarize data; inference functions return statistics, p-values, and degrees of freedom where applicable.

```python
from mathforge.statistics import confidence_interval, mean, variance
from mathforge.statistics.inference import one_sample_t_test

data = [1.1, 1.2, 0.9, 1.0]
print(mean(data), variance(data, sample=True))
print(confidence_interval(data))
print(one_sample_t_test(data, population_mean=0.0))
```

The library validates input shape and probabilities, but it cannot verify assumptions such as independent observations, normality, equal variance, or adequate expected frequencies. Assess them before interpreting a p-value.
