# Part E: Data Drift Detection

## Summary

- Features checked: 7
- Stable: 7
- Warning: 0
- Critical drift: 0
- Warning threshold: 0.1
- Critical threshold: 0.2

## Feature-level Results

| feature         | feature_type   |      psi | status   |
|:----------------|:---------------|---------:|:---------|
| city            | categorical    | 0.002264 | stable   |
| items           | numeric        | 0.000744 | stable   |
| order_value_inr | numeric        | 0.001676 | stable   |
| distance_km     | numeric        | 0.003085 | stable   |
| weather         | categorical    | 0.000682 | stable   |
| payment_mode    | categorical    | 0.001161 | stable   |
| promo_used      | numeric        | 0        | stable   |

## Methodology

Population Stability Index (PSI) compares training and test feature distributions. Test data is used as an offline proxy for incoming production data.
