# Part B — Neural Network Challenger

## 1. Objective

Develop a PyTorch neural network challenger for cancellation-risk
classification and compare it with the Stage 2 Logistic Regression baseline.

## 2. Data and Preprocessing

- Training records: 9568
- Testing records: 2392
- Input features: 34
- Stage 2 feature engineering and fitted preprocessing reused.
- Stratified training-validation split: 80/20.
- Random state: 42
- Training device: CPU.

## 3. Neural Network Architecture

Input → 64 → 32 → 1

- Batch Normalization and ReLU after the first two linear layers.
- Kaiming normal initialization for linear weights.
- Zero initialization for linear biases.
- Output layer produces one cancellation logit.

## 4. Training Configuration

- Optimizer: Adam
- Learning rate: 0.001
- Loss: Weighted Binary Cross-Entropy with logits.
- Positive class weight: Negative/positive training samples.
- Batch size: 256
- Maximum epochs: 60
- Early stopping patience: 8
- Validation selection metric: PR-AUC.

## 5. Training Results

- Best epoch: 12
- Best validation PR-AUC: 0.22743
- Epochs completed: 20

## 6. Test Set Performance

| Metric | Logistic Regression | Neural Network |
|---|---:|---:|
| Accuracy | 0.9360 | 0.7345 |
| Precision | 0.7000 | 0.1485 |
| Recall | 0.0446 | 0.6433 |
| F1 | 0.0838 | 0.2413 |
| PR-AUC | 0.2435 | 0.2232 |
| ROC-AUC | 0.7602 | 0.7560 |

Both models use a classification threshold of 0.50 for threshold-based metrics.

## 7. Model Persistence and Verification

- Model: `models/cancel_mlp.pt`
- Training history: `outputs/cancellation_mlp_history.csv`
- Comparison metrics: `outputs/cancellation_mlp_metrics.csv`
- Maximum logit difference after reload: 0.0000000000
- Reload equivalence tolerance: 1e-6.
- Model save and reload verification: PASSED.

## 8. Conclusion

The Neural Network challenger was trained using weighted binary cross-entropy
and validation PR-AUC-based early stopping.

Its test performance is compared with the Stage 2 Logistic Regression
baseline. The comparison helps determine whether the additional neural
network complexity provides a measurable improvement.
