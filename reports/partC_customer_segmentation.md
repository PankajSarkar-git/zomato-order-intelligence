# Part C: Customer Segmentation and PCA

## 1. Customer Segmentation

Customer segmentation was performed using four behavioural features:

- `monthly_orders`
- `avg_order_value_inr`
- `promo_share`
- `late_night_share`

All four features were standardised using `StandardScaler` before applying KMeans clustering.

KMeans was evaluated for K values from 2 to 7 using `n_init=10` and `random_state=42`.

### K Evaluation Results

|   K |      WCSS | Dunn Index |
| --: | --------: | ---------: |
|   2 | 3587.0425 |   0.174048 |
|   3 |  900.6426 |   0.334182 |
|   4 |  811.7905 |   0.010842 |
|   5 |  741.7513 |   0.013770 |
|   6 |  702.1487 |   0.028165 |
|   7 |  667.2131 |   0.028165 |

### Selected Number of Clusters: K = 3

K=3 was selected because the WCSS decreases sharply from K=2 to K=3, while improvements become smaller for higher K values. K=3 also achieves the highest Dunn Index (0.334182), indicating better cluster separation relative to cluster diameter.

## 2. Customer Segment Profiles

The following profiles show the mean values of the original, unscaled behavioural features.

| Segment | Customers | Monthly Orders | Avg Order Value (INR) | Promo Share | Late-Night Share |
| ------: | --------: | -------------: | --------------------: | ----------: | ---------------: |
|       0 |       338 |           5.08 |                647.27 |      0.1501 |           0.4016 |
|       1 |       842 |           3.06 |                280.62 |      0.1008 |           0.0545 |
|       2 |       620 |           9.01 |                421.31 |      0.4508 |           0.0974 |

### Segment 0: Premium Night Owls

- **Customer count:** 338 (18.78%)
- **Characteristics:** Higher average order value and a strong late-night ordering preference.
- **Business action:** Build premium restaurant partnerships and provide exclusive late-night offers.

### Segment 1: Occasional Budget Diners

- **Customer count:** 842 (46.78%)
- **Characteristics:** Lowest monthly order frequency and lowest average order value.
- **Business action:** Offer affordable meal combos and personalised re-engagement campaigns to increase ordering frequency.

### Segment 2: Frequent Deal Seekers

- **Customer count:** 620 (34.44%)
- **Characteristics:** Highest monthly order frequency and highest promotional offer usage.
- **Business action:** Introduce loyalty rewards and targeted promotional bundles to retain frequent customers.

## 3. Principal Component Analysis (PCA)

PCA was applied to the four standardised customer behavioural features to reduce dimensionality and understand the distribution of customer segments.

### Explained Variance

| Component | Explained Variance Ratio | Cumulative Variance |
| --------- | -----------------------: | ------------------: |
| PC1       |                 0.534105 |            0.534105 |
| PC2       |                 0.404573 |            0.938679 |
| PC3       |                 0.033699 |            0.972378 |
| PC4       |                 0.027622 |            1.000000 |

**Number of components required to explain at least 95% variance: 3.**

The first two components explain approximately 93.87% of the total variance. Three components are required to retain at least 95% of the variance.

### 2D PCA Segment Centroids

| Segment |       PC1 |       PC2 |
| ------: | --------: | --------: |
|       0 |  1.433960 |  2.230463 |
|       1 | -1.510578 |  0.039807 |
|       2 |  1.269723 | -1.270023 |

### PCA Limitations

PCA is a linear dimensionality-reduction technique, so it may not capture nonlinear relationships between customer behaviours. The transformed components are less interpretable than the original behavioural features, which can make business decisions harder to explain.

## 4. Conclusion

The KMeans analysis identified three meaningful customer segments based on ordering frequency, spending behaviour, promotional usage, and late-night activity. These segments support targeted business strategies for premium customers, occasional budget diners, and frequent deal seekers.

PCA showed that three components retain more than 95% of the dataset's variance, providing a compact representation of customer behaviour while preserving most of the information.
