# Statistics and probability

Statistics is split into three source modules:

- `mathforge.statistics.probability`: descriptive statistics, probability rules, common distributions, sampling, and z-based procedures.
- `mathforge.statistics.distributions`: Beta/Gamma/Multinomial functions, selected CDF/PPF helpers, and `RandomGenerator`.
- `mathforge.statistics.inference`: confidence intervals, t-tests, chi-square, ANOVA, effect size, bootstrap, and permutation testing.

The package-level import re-exports only `RandomGenerator`, `TestResult`, `confidence_interval`, `mean`, `median`, and `variance`. Use submodules for the rest. Results do not establish whether statistical assumptions hold. See the [statistics tutorial](../tutorials/statistics.md), [probability tutorial](../tutorials/probability.md), and [API reference](../api/statistics.md).
