
"""Analyze duplicate transactions and their fraud labels."""

import pandas as pd

DATASET_PATH = "data/creditcard.csv"


def analyze_duplicates():
    df = pd.read_csv(DATASET_PATH)

    feature_columns = [
        column for column in df.columns if column != "Class"
    ]

    # Identify repeated complete records.
    exact_duplicates = df.duplicated(keep="first")

    print("=" * 60)
    print("DUPLICATE TRANSACTION ANALYSIS")
    print("=" * 60)

    print(f"\nTotal transactions: {len(df):,}")
    print(f"Exact duplicate rows: {exact_duplicates.sum():,}")

    # Examine duplicate records by their actual labels.
    duplicate_rows = df[exact_duplicates]

    print("\nDuplicate rows by class:")
    print(duplicate_rows["Class"].value_counts().sort_index())

    # Check whether identical features have conflicting labels.
    feature_duplicates = df.duplicated(
        subset=feature_columns,
        keep=False
    )

    duplicate_groups = (
        df.loc[feature_duplicates]
        .groupby(feature_columns, dropna=False)["Class"]
        .nunique()
    )

    conflicting_groups = (duplicate_groups > 1).sum()

    print(
        "\nIdentical feature groups with conflicting labels:",
        conflicting_groups
    )

    print("\nOriginal class distribution:")
    print(df["Class"].value_counts().sort_index())

    print("\nDuplicate analysis completed.")


if __name__ == "__main__":
    analyze_duplicates()
