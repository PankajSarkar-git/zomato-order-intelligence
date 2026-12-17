# Part C: Item-Based Collaborative Filtering

## 1. Dataset Overview

The recommendation system uses `interactions.csv`, containing user-restaurant ratings.

- **Unique users:** 2,996
- **Unique restaurants:** 80
- **Total interactions:** 19,694
- **Matrix sparsity:** 91.78%
- **Rating range:** 1–5

The interaction matrix is highly sparse, so collaborative filtering helps identify restaurants with similar rating patterns.

## 2. Methodology

An 80/20 random train-test split was performed using `random_state=42`.

- Training interactions: 15,755
- Testing interactions: 3,939

User-mean centering was applied using training ratings only. Item-item cosine similarity was calculated between restaurant columns using the centred training matrix. Unrated entries were treated as zero.

For a user \(u\) and target restaurant \(i\), the prediction is:

\[
\hat r*{ui} =
\bar r_u +
\frac{
\sum*{j \in N*{10}^{+}(u,i)}
s*{ij}(r*{uj}-\bar r_u)
}{
\sum*{j \in N*{10}^{+}(u,i)} |s*{ij}|
}
\]

Where:

- \(\bar r_u\) is the user's training-rating mean.
- \(s\_{ij}\) is the cosine similarity between restaurants.
- \(N\_{10}^{+}(u,i)\) contains up to 10 positively similar restaurants rated by the user.
- Ties are resolved using the smaller restaurant ID.

If no positive neighbours are available, the user's mean rating is used. If the user has no training ratings, the global training mean is used.

## 3. Model Evaluation

The item-based collaborative filtering model was compared against a global-mean baseline using test RMSE.

| Model                              | Test RMSE |
| ---------------------------------- | --------: |
| Global Mean Baseline               |  1.175105 |
| Item-Based Collaborative Filtering |  1.005450 |

**RMSE improvement: 14.44%**

The item-based collaborative filtering model achieved a lower RMSE than the global-mean baseline, indicating better rating prediction performance on the held-out test data.

## 4. Top 5 Restaurant Recommendations

After evaluation, the model was refitted using all available interactions. Previously rated restaurants were excluded from recommendations.

### User 1

| Rank | Restaurant ID | Predicted Rating |
| ---: | ------------: | ---------------: |
|    1 |            71 |         2.469076 |
|    2 |            58 |         2.343936 |
|    3 |            56 |         2.288605 |
|    4 |            46 |         2.282392 |
|    5 |             6 |         2.278685 |

### User 2

| Rank | Restaurant ID | Predicted Rating |
| ---: | ------------: | ---------------: |
|    1 |            42 |         4.781524 |
|    2 |            68 |         4.723649 |
|    3 |            10 |         4.698831 |
|    4 |             8 |         4.680101 |
|    5 |            59 |         4.644614 |

### User 3

| Rank | Restaurant ID | Predicted Rating |
| ---: | ------------: | ---------------: |
|    1 |             1 |         4.000000 |
|    2 |            11 |         4.000000 |
|    3 |            12 |         4.000000 |
|    4 |            13 |         4.000000 |
|    5 |            14 |         4.000000 |

Predicted ratings were rounded to six decimal places before sorting. Recommendations are sorted by predicted rating in descending order, with smaller restaurant IDs used to break ties.

## 5. Conclusion

The item-based collaborative filtering model outperformed the global-mean baseline, reducing test RMSE by 14.44%. It generates personalised restaurant recommendations using similarities between restaurant rating patterns while excluding restaurants already rated by each user.
