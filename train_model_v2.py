
"""Experiment 2: AutoEncoder with validation-based threshold selection."""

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
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


DATASET_PATH = "data/creditcard.csv"
OUTPUT_DIR = "outputs/experiment2"

RANDOM_STATE = 42
EPOCHS = 20
BATCH_SIZE = 256
LEARNING_RATE = 0.001
HIDDEN_NEURONS = [64, 32]


def load_data():
    """Load data and remove exact duplicate rows."""

    df = pd.read_csv(DATASET_PATH)

    original_rows = len(df)
    df = df.drop_duplicates().reset_index(drop=True)

    X = df.drop(columns=["Class"])
    y = df["Class"]

    print("\nDATA PREPARATION")
    print("-" * 50)
    print(f"Original rows: {original_rows:,}")
    print(f"Duplicate rows removed: {original_rows - len(df):,}")
    print(f"Rows after cleaning: {len(df):,}")

    return X, y


def create_model(device):
    """Create the AutoEncoder."""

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


def select_threshold(y_validation, validation_scores):
    """Select the threshold that gives the best validation F1-score."""

    precision, recall, thresholds = precision_recall_curve(
        y_validation,
        validation_scores,
    )

    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-10)
    )

    best_index = f1_values.argmax()
    best_threshold = thresholds[best_index]

    return float(best_threshold), float(f1_values[best_index])


def main():
    X, y = load_data()

    # First split: 80% development data and 20% final test data.
    X_development, X_test, y_development, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Second split: divide development data into 60% training
    # and 20% validation relative to the complete dataset.
    X_train, X_validation, y_train, y_validation = train_test_split(
        X_development,
        y_development,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y_development,
    )

    # Train only on legitimate transactions.
    X_train_normal = X_train[y_train == 0]

    print("\nDATA SPLIT")
    print("-" * 50)
    print(f"Training transactions: {len(X_train):,}")
    print(f"Legitimate training transactions: {len(X_train_normal):,}")
    print(f"Validation transactions: {len(X_validation):,}")
    print(f"Testing transactions: {len(X_test):,}")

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

    # Select threshold using validation data only.
    validation_scores = model.decision_function(X_validation)

    threshold, validation_f1 = select_threshold(
        y_validation,
        validation_scores,
    )

    print("\nTHRESHOLD SELECTION")
    print("-" * 50)
    print(f"Selected threshold: {threshold:.12f}")
    print(f"Best validation F1-score: {validation_f1:.12f}")

    # Evaluate once on the untouched test data.
    test_scores = model.decision_function(X_test)
    test_predictions = (test_scores >= threshold).astype(int)

    metrics = {
        "experiment": "Experiment 2 - Validation Threshold Optimization",
        "threshold": threshold,
        "validation_f1_score": validation_f1,
        "precision": float(
            precision_score(y_test, test_predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_test, test_predictions, zero_division=0)
        ),
        "f1_score": float(
            f1_score(y_test, test_predictions, zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(y_test, test_scores)),
        "average_precision": float(
            average_precision_score(y_test, test_scores)
        ),
        "training_device": device,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "hidden_neurons": HIDDEN_NEURONS,
        "training_samples": int(len(X_train_normal)),
        "validation_samples": int(len(X_validation)),
        "testing_samples": int(len(X_test)),
    }

    print("\nFINAL TEST RESULTS")
    print("-" * 50)
    print(classification_report(
        y_test,
        test_predictions,
        zero_division=0,
    ))

    print("Evaluation metrics:")
    for name, value in metrics.items():
        print(f"{name}: {value}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Save evaluation metrics.
    with open(
        os.path.join(OUTPUT_DIR, "evaluation_metrics.json"),
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metrics, file, indent=4)

    # Save test predictions.
    results = X_test.copy()
    results["Actual_Class"] = y_test
    results["Predicted_Class"] = test_predictions
    results["Anomaly_Score"] = test_scores

    results.to_csv(
        os.path.join(OUTPUT_DIR, "test_predictions.csv"),
        index=False,
    )

    # Save confusion matrix.
    matrix = confusion_matrix(y_test, test_predictions)

    plt.figure(figsize=(6, 5))
    plt.imshow(matrix, interpolation="nearest")
    plt.title("Experiment 2 - Confusion Matrix")
    plt.colorbar()
    plt.xticks([0, 1], ["Legitimate", "Fraud"])
    plt.yticks([0, 1], ["Legitimate", "Fraud"])
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")

    for row in range(2):
        for column in range(2):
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

    print(f"\nExperiment 2 results saved in '{OUTPUT_DIR}'.")


if __name__ == "__main__":
    main()
