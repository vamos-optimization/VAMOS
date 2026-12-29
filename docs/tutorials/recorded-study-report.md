# Recorded study report

Source SHA-256: `95bc0783ac69b4d96baa72f251146d5719905a29e568271f5b3d28a4f63f7348`

All observations come from verified persisted runs. This report does not rerun optimization.

| Problem | Algorithm | Budget | Repeats | HV median [Q1, Q3] ↑ | IGD+ median [Q1, Q3] ↓ |
| --- | --- | ---: | ---: | --- | --- |
| zdt1 | moead | 200 | 10 | 9.272990 [9.136946, 9.787758] | 1.444705 [1.218372, 1.717692] |
| zdt1 | moead | 800 | 10 | 10.527311 [10.280170, 11.053801] | 0.702490 [0.436721, 0.957999] |
| zdt1 | moead | 2000 | 10 | 11.645153 [11.555767, 11.690273] | 0.067051 [0.044522, 0.137321] |
| zdt1 | nsgaii | 200 | 10 | 9.768761 [9.673728, 9.915476] | 1.118603 [0.896094, 1.320738] |
| zdt1 | nsgaii | 800 | 10 | 11.320392 [11.211871, 11.383002] | 0.268171 [0.222940, 0.396848] |
| zdt1 | nsgaii | 2000 | 10 | 11.707686 [11.692251, 11.718976] | 0.030541 [0.025193, 0.044977] |
| zdt2 | moead | 200 | 10 | 8.469463 [8.011665, 8.802680] | 2.309854 [2.019065, 2.592021] |
| zdt2 | moead | 800 | 10 | 9.970630 [9.543555, 10.168096] | 1.265547 [0.910268, 1.562648] |
| zdt2 | moead | 2000 | 10 | 11.095880 [10.976871, 11.198962] | 0.241949 [0.125911, 0.301295] |
| zdt2 | nsgaii | 200 | 10 | 9.165179 [8.981931, 9.233088] | 1.829512 [1.687968, 1.963302] |
| zdt2 | nsgaii | 800 | 10 | 10.509070 [10.486238, 10.640125] | 0.710542 [0.596607, 0.780407] |
| zdt2 | nsgaii | 2000 | 10 | 11.039830 [11.008922, 11.247592] | 0.298105 [0.117587, 0.326099] |

## What these observations show

At 2000 evaluations on **zdt1**, moead: median HV 11.645153, median IGD+ 0.067051 (10 repeats); nsgaii: median HV 11.707686, median IGD+ 0.030541 (10 repeats).

At 2000 evaluations on **zdt2**, moead: median HV 11.095880, median IGD+ 0.241949 (10 repeats); nsgaii: median HV 11.039830, median IGD+ 0.298105 (10 repeats).

Read higher HV and lower IGD+ as better under the declared references. Compare the spreads in the table and plots,
then limit any preference to these problems, settings, budgets and observed repeats; it is not evidence of general superiority.

![Budget comparison](../assets/studies/budget-comparison.svg)

![Final distributions](../assets/studies/final-distributions.svg)

## Interpretation limits

These are per-problem descriptive observations, not a general algorithm ranking.
Quartiles describe variability; they are not confidence intervals. Shared seed labels do not create paired samples.
The budget comparisons use fresh runs and charge every run in full; no continuous convergence history was recorded.
Only two problems are included. No p-value, significance claim, or algorithm-wide superiority is reported.
Do not average raw HV across different problems. See metrics.csv for each task, selected attempt, run ID and manifest hash.

[Download the observations](../assets/studies/recorded-measurements.json) · [Task metrics](../assets/studies/metrics.csv) · [Grouped summaries](../assets/studies/summary.csv)

Generated from the recorded protocol in [Study setup](study-setup.md#the-recorded-experiment). Follow [T08](t08-study-report.md) to rebuild this report without rerunning optimization.
