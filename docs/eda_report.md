# EDA Report

## Dataset

- Path: `..\data\processed\bank_marketing_processed.csv`
- Rows: 41188
- Columns: 21
- Target: `converted`

## Target Balance

- `0`: 0.8873458288821987
- `1`: 0.11265417111780131

## Missing Values

- No values

## Top Numeric Correlations With Target

- `nr.employed`: 0.35467829592142025
- `pdays`: 0.3249144776166296
- `euribor3m`: 0.30777140394072083
- `emp.var.rate`: 0.2983344261593771
- `previous`: 0.23018100321659038
- `cons.price.idx`: 0.13621121281923163
- `campaign`: 0.06635741475467098
- `cons.conf.idx`: 0.054877946053185876
- `age`: 0.03039880304000472

## Numeric Summary

```text
                  count      mean      std       min       25%       50%       75%       max
age             41188.0    40.024   10.421    17.000    32.000    38.000    47.000    98.000
campaign        41188.0     2.568    2.770     1.000     1.000     2.000     3.000    56.000
pdays           41188.0   962.475  186.911     0.000   999.000   999.000   999.000   999.000
previous        41188.0     0.173    0.495     0.000     0.000     0.000     0.000     7.000
emp.var.rate    41188.0     0.082    1.571    -3.400    -1.800     1.100     1.400     1.400
cons.price.idx  41188.0    93.576    0.579    92.201    93.075    93.749    93.994    94.767
cons.conf.idx   41188.0   -40.503    4.628   -50.800   -42.700   -41.800   -36.400   -26.900
euribor3m       41188.0     3.621    1.734     0.634     1.344     4.857     4.961     5.045
nr.employed     41188.0  5167.036   72.252  4963.600  5099.100  5191.000  5228.100  5228.100
converted       41188.0     0.113    0.316     0.000     0.000     0.000     0.000     1.000
```

## Notes

This report is generated automatically and should be reviewed before each demo.
Review leakage, suitability and monitoring notes in `docs/model_card.md` and
`docs/system_card.md` whenever the Kaggle source or synthetic policy changes.
