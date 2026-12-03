# Matched residual results

Each table averages the three XYZ noise levels and three training seeds.
`geometric_recovery.csv` reports absolute squared metrics after scaling by
10^6. The RGB-only interventions are relative to original RGB for each
checkpoint. The controlled crease alignment compares each model with its
own uniform-grey input. Confidence intervals are paired 95% object bootstrap
intervals. The flat-boundary table distinguishes a colour-induced change in
the prediction from error against the clean mesh.

See the [report](../../../reports/task5/residual/task5_report.tex) and
[reproduction steps](../../../src/task5/README.md) for definitions.
