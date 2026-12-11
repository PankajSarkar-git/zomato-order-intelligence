from pathlib import Path
import copy
import json
import random
import sys

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
)


# --------------------------------------------------
# 1. PROJECT PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent

# Required when loading the Stage 2 joblib pipeline.
# The saved pipeline references src.features.build_features.
sys.path.insert(0, str(ROOT_DIR))

DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "outputs"
MODEL_DIR = ROOT_DIR / "models"
REPORT_DIR = ROOT_DIR / "reports"

PIPELINE_PATH = MODEL_DIR / "cancel_pipeline.joblib"
MODEL_PATH = MODEL_DIR / "cancel_mlp.pt"
HISTORY_PATH = OUTPUT_DIR / "cancellation_mlp_history.csv"
METRICS_PATH = OUTPUT_DIR / "cancellation_mlp_metrics.csv"
REPORT_PATH = REPORT_DIR / "partB_neural_network.md"

TARGET = "cancelled"
RANDOM_STATE = 42

BATCH_SIZE = 256
MAX_EPOCHS = 60
PATIENCE = 8
LEARNING_RATE = 0.001

DEVICE = torch.device("cpu")

for folder in [OUTPUT_DIR, MODEL_DIR, REPORT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. REPRODUCIBILITY
# --------------------------------------------------

def set_seed(seed=RANDOM_STATE):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# --------------------------------------------------
# 3. NEURAL NETWORK ARCHITECTURE
# --------------------------------------------------

class CancellationMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),

            nn.Linear(32, 1),
        )

        self.initialize_weights()

    def initialize_weights(self):
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(
                    layer.weight,
                    nonlinearity="relu",
                )
                nn.init.zeros_(layer.bias)

            elif isinstance(layer, nn.BatchNorm1d):
                nn.init.ones_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.network(x).squeeze(1)


# --------------------------------------------------
# 4. LOAD DATA AND REUSE STAGE 2 PREPROCESSING
# --------------------------------------------------

def load_and_transform_data():
    print("Loading cancellation datasets...")

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    X_train = train_df.drop(columns=[TARGET])
    y_train = train_df[TARGET].astype(int).to_numpy()

    X_test = test_df.drop(columns=[TARGET])
    y_test = test_df[TARGET].astype(int).to_numpy()

    print("Loading fitted Stage 2 pipeline...")
    pipeline = joblib.load(PIPELINE_PATH)

    feature_builder = pipeline.named_steps["build_features"]
    preprocessor = pipeline.named_steps["preprocessor"]

    # Reuse the fitted Stage 2 feature engineering.
    X_train_features = feature_builder.transform(X_train)
    X_test_features = feature_builder.transform(X_test)

    # Reuse the fitted Stage 2 preprocessing.
    X_train_processed = preprocessor.transform(X_train_features)
    X_test_processed = preprocessor.transform(X_test_features)

    if hasattr(X_train_processed, "toarray"):
        X_train_processed = X_train_processed.toarray()

    if hasattr(X_test_processed, "toarray"):
        X_test_processed = X_test_processed.toarray()

    X_train_processed = np.asarray(
        X_train_processed,
        dtype=np.float32,
    )
    X_test_processed = np.asarray(
        X_test_processed,
        dtype=np.float32,
    )

    print("Training data:", X_train_processed.shape)
    print("Testing data:", X_test_processed.shape)

    return (
        X_train_processed,
        X_test_processed,
        y_train,
        y_test,
        pipeline,
        X_test,
    )


# --------------------------------------------------
# 5. STRATIFIED TRAIN-VALIDATION SPLIT
# --------------------------------------------------

def prepare_data(X, y):
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print("\nNeural Network Training Split:")
    print("Train:", X_train.shape)
    print("Validation:", X_val.shape)

    print("\nTraining class distribution:")
    print(pd.Series(y_train).value_counts().sort_index())

    X_train_tensor = torch.tensor(
        X_train,
        dtype=torch.float32,
    )
    X_val_tensor = torch.tensor(
        X_val,
        dtype=torch.float32,
    )
    y_train_tensor = torch.tensor(
        y_train,
        dtype=torch.float32,
    )
    y_val_tensor = torch.tensor(
        y_val,
        dtype=torch.float32,
    )

    train_dataset = TensorDataset(
        X_train_tensor,
        y_train_tensor,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=False,
    )

    return (
        train_loader,
        X_val_tensor,
        y_val_tensor,
        y_train,
    )


# --------------------------------------------------
# 6. TRAINING AND EARLY STOPPING
# --------------------------------------------------

def train_model(
    model,
    train_loader,
    X_val,
    y_val,
    y_train,
):
    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())

    if positive_count == 0:
        raise ValueError("Training split contains no positive cancellation cases.")

    pos_weight = torch.tensor(
        [negative_count / positive_count],
        dtype=torch.float32,
        device=DEVICE,
    )

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    best_val_pr_auc = -np.inf
    best_state = None
    best_epoch = 0
    patience_counter = 0

    history = []

    print("\nStarting Neural Network Training...")
    print("Device:", DEVICE)
    print("Positive class weight:", pos_weight.item())

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        total_loss = 0.0

        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(DEVICE)
            batch_y = batch_y.to(DEVICE)

            optimizer.zero_grad()

            logits = model(batch_X)
            loss = criterion(logits, batch_y)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(batch_y)

        train_loss = total_loss / len(train_loader.dataset)

        # Evaluate on validation data.
        model.eval()

        with torch.no_grad():
            val_logits = model(X_val.to(DEVICE))
            val_probabilities = torch.sigmoid(val_logits).cpu().numpy()

        val_pr_auc = average_precision_score(
            y_val.numpy(),
            val_probabilities,
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_pr_auc": val_pr_auc,
        })

        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"Loss: {train_loss:.5f} | "
            f"Validation PR-AUC: {val_pr_auc:.5f}"
        )

        if val_pr_auc > best_val_pr_auc + 1e-6:
            best_val_pr_auc = val_pr_auc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= PATIENCE:
            print(f"\nEarly stopping triggered at epoch {epoch}.")
            break

    if best_state is None:
        raise RuntimeError("Training failed to produce a best model.")

    model.load_state_dict(best_state)

    print("\nBest epoch:", best_epoch)
    print("Best validation PR-AUC:", round(best_val_pr_auc, 5))

    return model, pd.DataFrame(history), best_epoch, best_val_pr_auc


# --------------------------------------------------
# 7. TEST SET EVALUATION
# --------------------------------------------------

def evaluate_model(y_true, probabilities, model_name):
    predictions = (probabilities >= 0.50).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "Model": model_name,
        "Threshold": 0.50,
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(
            y_true,
            predictions,
            zero_division=0,
        ),
        "Recall": recall_score(
            y_true,
            predictions,
            zero_division=0,
        ),
        "F1": f1_score(
            y_true,
            predictions,
            zero_division=0,
        ),
        "PR_AUC": average_precision_score(
            y_true,
            probabilities,
        ),
        "ROC_AUC": roc_auc_score(
            y_true,
            probabilities,
        ),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


# --------------------------------------------------
# 8. SAVE, RELOAD AND VERIFY MODEL
# --------------------------------------------------

def save_and_verify(model, input_dim, X_test):
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "input_dim": input_dim,
        "architecture": [64, 32, 1],
        "random_state": RANDOM_STATE,
        "threshold": 0.50,
    }

    torch.save(checkpoint, MODEL_PATH)
    print("\nSaved model:", MODEL_PATH)

    model.eval()

    verification_input = torch.tensor(
        X_test[:32],
        dtype=torch.float32,
        device=DEVICE,
    )

    with torch.no_grad():
        original_logits = model(verification_input)

    loaded_checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
    )

    reloaded_model = CancellationMLP(
        loaded_checkpoint["input_dim"]
    ).to(DEVICE)

    reloaded_model.load_state_dict(
        loaded_checkpoint["model_state_dict"]
    )
    reloaded_model.eval()

    with torch.no_grad():
        reloaded_logits = reloaded_model(verification_input)

    max_difference = torch.max(
        torch.abs(original_logits - reloaded_logits)
    ).item()

    print(
        "Reload verification max logit difference:",
        max_difference,
    )

    if max_difference > 1e-6:
        raise RuntimeError("Model reload verification failed.")

    print("Model reload verification PASSED.")

    return reloaded_model, max_difference


# --------------------------------------------------
# 9. MAIN
# --------------------------------------------------

def main():
    set_seed()

    print("=" * 60)
    print("PART B - NEURAL NETWORK CHALLENGER")
    print("=" * 60)

    (
        X_train,
        X_test,
        y_train,
        y_test,
        baseline_pipeline,
        X_test_raw,
    ) = load_and_transform_data()

    (
        train_loader,
        X_val,
        y_val,
        y_train_split,
    ) = prepare_data(X_train, y_train)

    input_dim = X_train.shape[1]
    print("\nInput features:", input_dim)

    model = CancellationMLP(input_dim).to(DEVICE)

    model, history, best_epoch, best_val_pr_auc = train_model(
        model,
        train_loader,
        X_val,
        y_val,
        y_train_split,
    )

    history.to_csv(HISTORY_PATH, index=False)

    model, max_logit_difference = save_and_verify(
        model,
        input_dim,
        X_test,
    )

    # Neural Network test predictions.
    X_test_tensor = torch.tensor(
        X_test,
        dtype=torch.float32,
        device=DEVICE,
    )

    model.eval()
    with torch.no_grad():
        test_logits = model(X_test_tensor)
        mlp_probabilities = torch.sigmoid(test_logits).cpu().numpy()

    mlp_metrics = evaluate_model(
        y_test,
        mlp_probabilities,
        "Neural Network MLP",
    )

    # Stage 2 Logistic Regression baseline on the same test rows.
    baseline_probabilities = baseline_pipeline.predict_proba(
        X_test_raw
    )[:, 1]

    baseline_metrics = evaluate_model(
        y_test,
        baseline_probabilities,
        "Logistic Regression",
    )

    comparison = pd.DataFrame([
        baseline_metrics,
        mlp_metrics,
    ])

    comparison.to_csv(METRICS_PATH, index=False)

    print("\nTEST SET COMPARISON")
    print(comparison.to_string(index=False))

    report = f"""# Part B — Neural Network Challenger

## 1. Objective

Develop a PyTorch neural network challenger for cancellation-risk
classification and compare it with the Stage 2 Logistic Regression baseline.

## 2. Data and Preprocessing

- Training records: {len(y_train)}
- Testing records: {len(y_test)}
- Input features: {input_dim}
- Stage 2 feature engineering and fitted preprocessing reused.
- Stratified training-validation split: 80/20.
- Random state: {RANDOM_STATE}
- Training device: CPU.

## 3. Neural Network Architecture

Input → 64 → 32 → 1

- Batch Normalization and ReLU after the first two linear layers.
- Kaiming normal initialization for linear weights.
- Zero initialization for linear biases.
- Output layer produces one cancellation logit.

## 4. Training Configuration

- Optimizer: Adam
- Learning rate: {LEARNING_RATE}
- Loss: Weighted Binary Cross-Entropy with logits.
- Positive class weight: Negative/positive training samples.
- Batch size: {BATCH_SIZE}
- Maximum epochs: {MAX_EPOCHS}
- Early stopping patience: {PATIENCE}
- Validation selection metric: PR-AUC.

## 5. Training Results

- Best epoch: {best_epoch}
- Best validation PR-AUC: {best_val_pr_auc:.5f}
- Epochs completed: {len(history)}

## 6. Test Set Performance

| Metric | Logistic Regression | Neural Network |
|---|---:|---:|
| Accuracy | {baseline_metrics['Accuracy']:.4f} | {mlp_metrics['Accuracy']:.4f} |
| Precision | {baseline_metrics['Precision']:.4f} | {mlp_metrics['Precision']:.4f} |
| Recall | {baseline_metrics['Recall']:.4f} | {mlp_metrics['Recall']:.4f} |
| F1 | {baseline_metrics['F1']:.4f} | {mlp_metrics['F1']:.4f} |
| PR-AUC | {baseline_metrics['PR_AUC']:.4f} | {mlp_metrics['PR_AUC']:.4f} |
| ROC-AUC | {baseline_metrics['ROC_AUC']:.4f} | {mlp_metrics['ROC_AUC']:.4f} |

Both models use a classification threshold of 0.50 for threshold-based metrics.

## 7. Model Persistence and Verification

- Model: `models/cancel_mlp.pt`
- Training history: `outputs/cancellation_mlp_history.csv`
- Comparison metrics: `outputs/cancellation_mlp_metrics.csv`
- Maximum logit difference after reload: {max_logit_difference:.10f}
- Reload equivalence tolerance: 1e-6.
- Model save and reload verification: PASSED.

## 8. Conclusion

The Neural Network challenger was trained using weighted binary cross-entropy
and validation PR-AUC-based early stopping.

Its test performance is compared with the Stage 2 Logistic Regression
baseline. The comparison helps determine whether the additional neural
network complexity provides a measurable improvement.
"""

    REPORT_PATH.write_text(report, encoding="utf-8")

    print("\nAll outputs saved:")
    print("Model:", MODEL_PATH)
    print("History:", HISTORY_PATH)
    print("Metrics:", METRICS_PATH)
    print("Report:", REPORT_PATH)

    print("\nNEURAL NETWORK CHALLENGER COMPLETE")


if __name__ == "__main__":
    main()
