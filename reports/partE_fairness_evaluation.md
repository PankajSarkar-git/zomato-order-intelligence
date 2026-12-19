# Part E: Fairness Evaluation

## Evaluation Setup

- Model: Saved cancellation classification pipeline
- Dataset: Test dataset
- Grouping feature: city
- Decision threshold: 0.1
- Positive class: Cancelled order

## City-level Results

|   samples |   actual_cancellation_rate |   predicted_cancellation_rate |   precision |   recall_tpr |   false_positive_rate |   true_positives |   false_positives |   true_negatives |   false_negatives | city      |
|----------:|---------------------------:|------------------------------:|------------:|-------------:|----------------------:|-----------------:|------------------:|-----------------:|------------------:|:----------|
|       518 |                     0.0637 |                        0.1718 |      0.1348 |       0.3636 |                0.1588 |               12 |                77 |              408 |                21 | Bengaluru |
|       450 |                     0.0556 |                        0.1556 |      0.2286 |       0.64   |                0.1271 |               16 |                54 |              371 |                 9 | Delhi     |
|       426 |                     0.0681 |                        0.1549 |      0.2424 |       0.5517 |                0.1259 |               16 |                50 |              347 |                13 | Hyderabad |
|       525 |                     0.0552 |                        0.2457 |      0.1628 |       0.7241 |                0.2177 |               21 |               108 |              388 |                 8 | Mumbai    |
|       473 |                     0.0867 |                        0.1586 |      0.24   |       0.439  |                0.1319 |               18 |                57 |              375 |                23 | Pune      |

## Fairness Gaps

- actual_cancellation_rate: 0.0315
- predicted_cancellation_rate: 0.0908
- precision: 0.1076
- recall_tpr: 0.3605
- false_positive_rate: 0.0918

## Interpretation and Limitations

City is used as a geographic grouping variable for a group-level fairness diagnostic. It is not necessarily a protected attribute. Differences in metrics may reflect sample size, class prevalence, or data distribution. These results alone do not establish discrimination or causation. Small group sizes can make metrics unstable.
