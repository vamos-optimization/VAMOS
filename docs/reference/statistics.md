---
description: Statistical tests, effect sizes, corrections for several comparisons and rankings that VAMOS uses to compare algorithms, with their conventions.
---

# Statistical methods

VAMOS compares algorithms with one implementation of each statistical method.
Studio's Statistical Comparison page, the analysis helpers of `vamos.ux.api`,
the reports of `vamos bench` and the statistical finisher of `vamos tune` all
use it, so the same data give the same p-values, effect sizes and ranks
everywhere. This page states the conventions and the methods; the guides of
those tools say what they report.

**Development after 1.6.0:** [`vamos.statistics`](api/statistics.md) is a stable
facade of these functions, to compare your own results with them.

!!! warning "Experimental surface"
    The tools that report these statistics are experimental, as the
    [stability policy](../project/stability-and-versioning.md) lists, and their
    output may change in a minor release. The functions of `vamos.statistics` are
    stable.

## Conventions

- **Direction.** Every method that ranks or compares takes the indicator's
  direction: `higher_is_better=True` for hypervolume, `False` for IGD+, the
  epsilon indicators and the other distances.
- **Score matrices.** A comparison over problems has one row per problem (the
  paired block) and one column per algorithm, and each cell is one summary of
  the runs, such as their median. Seeds are not extra problems.
- **Ranks.** Rank 1 is the best. Tied values share the average of their ranks.
- **Infinities.** A run without a feasible solution takes the worst value of the
  indicator (`0` for hypervolume, `+inf` for IGD+). An infinity ranks as the
  worst value, two infinities tie, and an infinity against a finite value is the
  largest difference.
- **Undefined tests.** When samples cannot differ (a sample is empty, every
  value is equal, every paired difference is zero, or every problem ties every
  algorithm), the test reports no evidence of a difference, p-value 1, instead
  of NaN or an error.
- **NaN.** A corrected set of p-values leaves a NaN p-value out of the
  hypotheses and keeps it NaN. The Friedman test refuses a NaN score: drop or
  impute it first.

## Methods

| Method | What it computes | In `vamos.statistics` | Used by | Reference |
| --- | --- | --- | --- | --- |
| Mann-Whitney rank-sum test | Two-sided test of two independent samples, such as the runs of two algorithms on one problem: SciPy's exact distribution for small samples without ties, otherwise the normal approximation with tie and continuity corrections | `rank_sum_test` | Studio verdicts; the `+`/`-` marks of `vamos bench` tables | Mann and Whitney (1947) |
| Wilcoxon signed-rank test | Two-sided test of paired differences, one per problem; zero differences count in the ranking and not in the statistic (Pratt's method) | `signed_rank_test` | `pairwise_wilcoxon`; `statistics.json` of `vamos bench` | Wilcoxon (1945); Pratt (1959) |
| Friedman test | Chi-square statistic of the algorithms' ranks over problems, with SciPy's tie correction; needs 3 algorithms, 2 problems and no NaN | `friedman`; the ranks, `average_ranks` | `friedman_test`; `statistics.json`; Studio's Ranking; the finisher's `--finisher-use-friedman` pre-check | Friedman (1937); Demšar (2006) |
| Nemenyi critical difference | `CD = q_alpha * sqrt(k (k + 1) / (6 N))` for `k` algorithms on `N` problems, with Demšar's Table 5 for alpha 0.05 and 0.10 up to ten algorithms and the studentized range quantile otherwise | `nemenyi_critical_difference` | `plot_critical_distance`; Studio's Ranking; `cd_<metric>.pdf` of `vamos bench` | Nemenyi (1963); Demšar (2006) |
| Holm's correction | Step-down adjusted p-values: the `i`-th smallest of `m` times `m - i + 1`, never smaller than the one before | `holm` | `p_adjusted` of `pairwise_wilcoxon`; Studio's comparisons | Holm (1979) |
| Benjamini-Hochberg correction | False-discovery-rate adjusted p-values: the `i`-th smallest of `m` times `m / i`, never larger than the ones after | `benjamini_hochberg` | Studio's comparisons | Benjamini and Hochberg (1995) |
| Post-hoc test against a pivot | `z = (R_i - R_pivot) / sqrt(k (k + 1) / (6 N))` on average ranks, two-sided normal p-values, Holm's correction over the `k - 1` comparisons | No | Studio's Ranking | Demšar (2006), Section 3.2.2 |
| Vargha-Delaney A12 | `P(a > b) + P(a = b) / 2` over all pairs of runs, oriented so that above 0.5 favours the first algorithm; negligible below 0.56, small from 0.56, medium from 0.64, large from 0.71, and symmetrically below 0.5 | `a12`, `a12_magnitude` | Studio's comparisons; `vargha_delaney_a12` and `a12_magnitude` of the tuning API | Vargha and Delaney (2000) |
| Attainment surfaces | For two minimized objectives, the staircase of the points attained by at least `level` of the runs | `attainment_surface_2d` | Studio's Attainment tab | Fonseca and Fleming (1996); Grunert da Fonseca et al. (2001) |

The racing tuner of `vamos tune` keeps its own elimination procedures, because
they reproduce irace's: the F-race (Friedman test with Conover's post-hoc
comparison), a signed-rank test with the normal approximation of R's
`wilcox.test(exact = FALSE)` for two configurations, and paired t-tests with
Holm's step-down rule. [Hyperparameter tuning](../topics/tuning.md) describes them.

## Verification

The tests of these methods check them against values that do not come from the
code under test: hand-worked exact distributions of the rank tests, the rank sums
of a Friedman example, the published examples of Benjamini and Hochberg (1995)
and Demšar (2006), the identity between A12 and the Mann-Whitney U statistic,
and, for attainment surfaces, the empirical attainment function of
[moocore](https://multi-objective.github.io/moocore/python/).

**Development after 1.6.0:** Studio, the analysis helpers, `vamos bench` and
`vamos tune` share these implementations. Three results change:

- the Friedman test of problems that tie every algorithm gives statistic 0 and
  p-value 1 in `friedman_test` and in `statistics.json`, which recorded NaN
  (`null`), as Studio already did;
- the statistical finisher of `vamos tune` reports `friedman_no_difference`
  with `friedman_pvalue` 1 when every block ties every candidate; it ran the
  paired tests instead, which kept every candidate, so the winner is the same;
- `a12_magnitude` calls an A12 of 0.71 large, as it called 0.29; floating-point
  rounding made it medium.

## References

- Benjamini, Y., and Hochberg, Y. (1995). Controlling the false discovery rate:
  a practical and powerful approach to multiple testing. *Journal of the Royal
  Statistical Society B*, 57(1), 289–300.
- Demšar, J. (2006). Statistical comparisons of classifiers over multiple data
  sets. *Journal of Machine Learning Research*, 7, 1–30.
- Fonseca, C. M., and Fleming, P. J. (1996). On the performance assessment and
  comparison of stochastic multiobjective optimizers. *PPSN IV*, 584–593.
- Friedman, M. (1937). The use of ranks to avoid the assumption of normality
  implicit in the analysis of variance. *Journal of the American Statistical
  Association*, 32(200), 675–701.
- Grunert da Fonseca, V., Fonseca, C. M., and Hall, A. O. (2001). Inferential
  performance assessment of stochastic optimisers and the attainment function.
  *EMO 2001*, 213–225.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure.
  *Scandinavian Journal of Statistics*, 6(2), 65–70.
- Mann, H. B., and Whitney, D. R. (1947). On a test of whether one of two random
  variables is stochastically larger than the other. *Annals of Mathematical
  Statistics*, 18(1), 50–60.
- Nemenyi, P. B. (1963). *Distribution-free multiple comparisons*. PhD thesis,
  Princeton University.
- Pratt, J. W. (1959). Remarks on zeros and ties in the Wilcoxon signed rank
  procedures. *Journal of the American Statistical Association*, 54(287),
  655–667.
- Vargha, A., and Delaney, H. D. (2000). A critique and improvement of the CL
  common language effect size statistics of McGraw and Wong. *Journal of
  Educational and Behavioral Statistics*, 25(2), 101–132.
- Wilcoxon, F. (1945). Individual comparisons by ranking methods. *Biometrics
  Bulletin*, 1(6), 80–83.
