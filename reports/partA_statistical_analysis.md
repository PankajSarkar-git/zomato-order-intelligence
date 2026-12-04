# Part A - Statistical Analysis Report

**Significance level (alpha):** 0.05

## 1. Clear Weather vs Rain

### Normality Check

| Group | Shapiro Statistic | P-value | Normality |
|---|---:|---:|---|
| Clear | 0.9658 | 2.174667e-09 | Not normal |
| Rain | 0.9823 | 9.231738e-06 | Not normal |

**Selected test:** Mann-Whitney U Test

**H0:** Delivery-time distributions are the same under clear weather and rain.

**H1:** Delivery-time distributions differ between clear weather and rain.

**Test statistic:** 89128.5000

**P-value:** 3.995956e-15

**Alpha:** 0.05

**Business decision:** Reject H0. Weather conditions are statistically associated with differences in delivery-time distributions.

## 2. Delivery Time Across Five Cities

Kruskal-Wallis test was used to compare delivery-time distributions across the five cities.

**H0:** Delivery-time distributions are the same across all five cities.

**H1:** At least one city has a different delivery-time distribution.

**Test statistic (H):** 2.9936

**P-value:** 5.588984e-01

**Alpha:** 0.05

**Business decision:** Fail to reject H0. There is insufficient evidence of a difference in delivery-time distributions across cities.

## 3. Payment Mode vs Cancellation

**H0:** Payment mode and order cancellation are independent.

**H1:** Payment mode and order cancellation are associated.

### Observed Frequency Table

| payment_mode   |    0 |   1 |
|:---------------|-----:|----:|
| card           | 1841 |  96 |
| cod            | 1574 | 247 |
| upi            | 4653 | 245 |
| wallet         |  874 |  38 |

### Expected Frequency Table

| payment_mode   |       0 |      1 |
|:---------------|--------:|-------:|
| card           | 1810.27 | 126.73 |
| cod            | 1701.86 | 119.14 |
| upi            | 4577.54 | 320.46 |
| wallet         |  852.33 |  59.67 |

**Chi-square statistic:** 182.2249

**Degrees of freedom:** 3

**P-value:** 2.917233e-39

**Alpha:** 0.05

**Business decision:** Reject H0. Payment mode and order cancellation have a statistically significant association.

**Interpretation:** A statistically significant association does not prove that payment mode causes order cancellation.

## 4. 95% Confidence Interval

Formula: Mean +/- 1.96 * (Sample Standard Deviation / Square Root of Sample Size)

- Sample size: 9,568
- Mean delivery time: 53.92 minutes
- Standard deviation: 14.56
- Standard error: 0.1488
- 95% confidence interval: 53.62 to 54.21 minutes

**Interpretation:** We are 95% confident that the population mean delivery time lies within this calculated interval, under the sampling assumptions.

## 5. Type I and Type II Errors

**Type I Error:** Rejecting the null hypothesis when it is actually true. In Test 1, this means concluding that clear weather and rain have different delivery-time distributions when no true difference exists.

**Type II Error:** Failing to reject the null hypothesis when it is actually false. In Test 1, this means missing a real difference in delivery-time distributions between clear weather and rain.

**Note:** Statistical significance indicates evidence of a difference or association, not proof of causation.
