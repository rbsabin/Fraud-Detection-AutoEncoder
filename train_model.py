
"""Train and evaluate a PyOD AutoEncoder for credit-card fraud detection."""

import json
import os

import matplotlib.pyplot as plt
import pandas as pd
import torch

from pyod.models.auto_encoder import AutoEncoder
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


DATASET_PATH = "data/creditcard.csv"
OUTPUT_DIR = "outputs"
RANDOM_STATE = 42

EPOCHS = 20
BATCH_SIZE = 256
LEARNING_RATE = 0.001
HIDDEN_NEURONS = [64, 32]


def load_and_prepare_data():
    """Load the dataset and remove exact duplicate rows."""

    df = pd.read_csv(DATASET_PATH)

    original_rows = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    removed_rows = original_rows - len(df)

    X = df.drop(columns=["Class"])
    y = df["Class"]

    print("\nDATA PREPARATION")
    print("-" * 50)
    print(f"Original rows: {original_rows:,}")
    print(f"Duplicate rows removed: {removed_rows:,}")
    print(f"Rows after cleaning: {len(df):,}")
    print(f"Features: {X.shape[1]}")
    print("\nClass distribution:")
    print(y.value_counts().sort_index())

    return X, y, removed_rows


def create_model(device):
    """Create the AutoEncoder with the selected device."""

    return AutoEncoder(
        contamination=492 / 284807,
        preprocessing=True,
        lr=LEARNING_RATE,
        epoch_num=EPOCHS,
        batch_size=BATCH_SIZE,
        optimizer_name="adam",
        device=device,
        random_state=RANDOM_STATE,
        verbose=1,
        hidden_neuron_list=HIDDEN_NEURONS,
    )


def train_and_evaluate(X, y):
    """Split the data, train on legitimate transactions, and evaluate."""

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Train the AutoEncoder only with legitimate transactions.
    X_train_normal = X_train[y_train == 0]

    print("\nTRAINING DATA")
    print("-" * 50)
    print(f"Training transactions: {len(X_train):,}")
    print(f"Legitimate transactions used for training: {len(X_train_normal):,}")
    print(f"Testing transactions: {len(X_test):,}")

    # Try Apple's MPS device first. Use CPU if MPS training fails.
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"\nSelected device: {device}")

    try:
        model = create_model(device)
        model.fit(X_train_normal)

    except Exception as error:
        if device != "mps":
            raise

        print("\nMPS training failed. Retrying with CPU.")
        print(f"Reason: {error}")

        device = "cpu"
        model = create_model(device)
        model.fit(X_train_normal)

    # Higher anomaly scores indicate more unusual transactions.
    anomaly_scores = model.decision_function(X_test)
    predictions = model.predict(X_test)

    # Calculate evaluation metrics.
    metrics = {
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, anomaly_scores)),
        "average_precision": float(
            average_precision_score(y_test, anomaly_scores)
        ),
        "training_device": device,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "hidden_neurons": HIDDEN_NEURONS,
        "training_samples": int(len(X_train_normal)),
        "testing_samples": int(len(X_test)),
    }

    print("\nMODEL EVALUATION")
    print("-" * 50)
    print(classification_report(y_test, predictions, zero_division=0))

    print("Evaluation metrics:")
    for name, value in metrics.items():
        print(f"{name}: {value}")

    # Save predictions and evaluation results.
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    results = X_test.copy()
    results["Actual_Class"] = y_test
    results["Predicted_Class"] = predictions
    results["Anomaly_Score"] = anomaly_scores

    results.to_csv(
        os.path.join(OUTPUT_DIR, "test_predictions.csv"),
        index=False,
    )

    with open(
        os.path.join(OUTPUT_DIR, "evaluation_metrics.json"),
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metrics, file, indent=4)

    # Save confusion matrix.
    matrix = confusion_matrix(y_test, predictions)

    plt.figure(figsize=(6, 5))
    plt.imshow(matrix, interpolation="nearest")
    plt.title("AutoEncoder - Confusion Matrix")
    plt.colorbar()
    plt.xticks([0, 1], ["Legitimate", "Fraud"])
    plt.yticks([0, 1], ["Legitimate", "Fraud"])
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")

    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            plt.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
            )

    plt.tight_layout()
    plt.savefig(
        os.path.join(OUTPUT_DIR, "confusion_matrix.png"),
        dpi=300,
    )
    plt.close()

    print(f"\nResults saved in the '{OUTPUT_DIR}' folder.")


def main():
    X, y, _ = load_and_prepare_data()
    train_and_evaluate(X, y)


if __name__ == "__main__":
    main()
