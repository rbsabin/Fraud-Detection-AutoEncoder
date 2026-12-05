
"""
Dataset inspection script for the Credit Card Fraud Detection project.

This script examines the dataset structure, data types, missing
values, duplicate records, and fraud distribution.
"""

import pandas as pd
from pathlib import Path


# Define the dataset location
DATASET_PATH = Path("data/creditcard.csv")


def inspect_dataset():
    """Load and display basic information about the dataset."""

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    print("=" * 65)
    print("CREDIT CARD FRAUD DETECTION - DATASET INSPECTION")
    print("=" * 65)

    # Load transaction data
    df = pd.read_csv(DATASET_PATH)

    # Display dataset dimensions
    print("\n1. DATASET DIMENSIONS")
    print(f"Total transactions: {df.shape[0]:,}")
    print(f"Total columns: {df.shape[1]}")

    # Display column names
    print("\n2. COLUMN NAMES")
    print(df.columns.tolist())

    # Display sample records
    print("\n3. FIRST FIVE RECORDS")
    print(df.head().to_string())

    # Display data types
    print("\n4. DATA TYPES")
    print(df.dtypes.to_string())

    # Check missing values
    print("\n5. MISSING VALUES")
    print(df.isnull().sum().to_string())
    print(f"Total missing values: {df.isnull().sum().sum():,}")

    # Check duplicate records
    print("\n6. DUPLICATE RECORDS")
    print(f"Duplicate rows: {df.duplicated().sum():,}")

    # Display numerical statistics
    print("\n7. NUMERICAL SUMMARY")
    print(df.describe().to_string())

    # Examine actual fraud distribution
    print("\n8. FRAUD DISTRIBUTION")

    if "Class" in df.columns:
        counts = df["Class"].value_counts().sort_index()

        print(counts.to_string())

        print("\nPercentage distribution:")
        print(
            (df["Class"].value_counts(normalize=True) * 100)
            .sort_index()
            .round(4)
            .to_string()
        )

        print("\nClass interpretation:")
        print("0 = Legitimate transaction")
        print("1 = Fraudulent transaction")
    else:
        print(
            "No column named 'Class' was found. "
            "We need to identify the actual fraud label."
        )

    print("\n" + "=" * 65)
    print("DATASET INSPECTION COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    inspect_dataset()
