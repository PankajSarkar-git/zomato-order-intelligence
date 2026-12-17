# Part D – Support Ticket Triage Classification

## 1. Objective

The objective is to automatically classify incoming customer support tickets into predefined categories using Natural Language Processing (NLP) and machine learning.

## 2. Dataset

The model uses the generated support ticket dataset.

- Total valid tickets: 600
- Training samples: 450
- Testing samples: 150
- Number of categories: 6

### Ticket Categories

1. Account
2. Delivery Delay
3. Food Quality
4. Payment Failure
5. Refund
6. Wrong Item

## 3. Model Architecture

A machine learning pipeline was developed using:

- **TF-IDF Vectorizer:** Converts ticket text into numerical features.
- **N-grams:** Uses unigram and bigram features.
- **Logistic Regression:** Performs multi-class ticket classification.
- **Class Weighting:** Uses balanced class weights.

The dataset was split using stratified sampling with a test size of 25% and random state 42.

## 4. Evaluation Results

| Metric                  | Result |
| ----------------------- | -----: |
| Total Tickets           |    600 |
| Training Tickets        |    450 |
| Testing Tickets         |    150 |
| Accuracy                |   100% |
| Invalid Predictions     |      0 |
| Invalid Prediction Rate |     0% |

## 5. Per-Class Performance

| Category        | Precision | Recall | F1-score |
| --------------- | --------: | -----: | -------: |
| Account         |      1.00 |   1.00 |     1.00 |
| Delivery Delay  |      1.00 |   1.00 |     1.00 |
| Food Quality    |      1.00 |   1.00 |     1.00 |
| Payment Failure |      1.00 |   1.00 |     1.00 |
| Refund          |      1.00 |   1.00 |     1.00 |
| Wrong Item      |      1.00 |   1.00 |     1.00 |

## 6. Confusion Matrix

| Actual / Predicted | Account | Delivery Delay | Food Quality | Payment Failure | Refund | Wrong Item |
| ------------------ | ------: | -------------: | -----------: | --------------: | -----: | ---------: |
| Account            |      24 |              0 |            0 |               0 |      0 |          0 |
| Delivery Delay     |       0 |             24 |            0 |               0 |      0 |          0 |
| Food Quality       |       0 |              0 |           24 |               0 |      0 |          0 |
| Payment Failure    |       0 |              0 |            0 |              26 |      0 |          0 |
| Refund             |       0 |              0 |            0 |               0 |     25 |          0 |
| Wrong Item         |       0 |              0 |            0 |               0 |      0 |         27 |

## 7. Generated Artifacts

- `outputs/partD_ticket_triage_metrics.json`
- `outputs/partD_ticket_triage_model.joblib`
- `scripts/partD_ticket_triage.py`

## 8. Limitations

The model achieved 100% accuracy on the generated synthetic dataset. However, this result does not guarantee the same performance on real-world customer support messages.

Further evaluation using diverse, real-world and previously unseen ticket text is required.

## 9. Conclusion

The ticket triage classifier successfully classified all 150 test tickets into their correct categories.

The TF-IDF and Logistic Regression pipeline provides a lightweight, locally executable solution for automated support ticket classification.
