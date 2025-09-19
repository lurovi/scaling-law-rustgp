import pandas as pd
import numpy as np

# === User settings ===


l = []


# 1196_BNG_pharynx
dataset_name = '1196_BNG_pharynx'
dataset_path = "../datasets/1196_BNG_pharynx.tsv"   # <-- change to your dataset path
categorical_cols = ["Grade", "Site", "T", "N"]  # list of categorical columns
boolean_cols = ["sex", "Treatment", "Status"]    # list of boolean columns

l.append((dataset_name, dataset_path, categorical_cols, boolean_cols))

# 1191_BNG_pbc
dataset_name = '1191_BNG_pbc'
dataset_path = "../datasets/1191_BNG_pbc.tsv"   # <-- change to your dataset path
categorical_cols = ["Z7", "Z17"]  # list of categorical columns
boolean_cols = ["D", "Z1", "Z3", "Z4", "Z5", "Z6"]    # list of boolean columns

l.append((dataset_name, dataset_path, categorical_cols, boolean_cols))

# 1595_poker
dataset_name = '1595_poker'
dataset_path = "../datasets/1595_poker.tsv"   # <-- change to your dataset path
categorical_cols = ["att_1", "att_3", "att_5", "att_7", "att_9"]  # list of categorical columns
boolean_cols = []    # list of boolean columns

l.append((dataset_name, dataset_path, categorical_cols, boolean_cols))

# =============================================================================================

for dataset_name, dataset_path, categorical_cols, boolean_cols in l:
    # === Load dataset ===
    print("Loading dataset...")
    df = pd.read_csv(dataset_path, sep="\t", header=0)
    print("Shape ", df.shape)

    # === Process categorical variables (one-hot encoding, as floats) ===
    if categorical_cols:
        print("One-hot encoding categorical columns...")
        df = pd.get_dummies(df, columns=categorical_cols, dtype=float)

    # === Process boolean variables (convert to float) ===
    if boolean_cols:
        print("Converting boolean columns to float...")
        for col in boolean_cols:
            df[col] = df[col].astype(float)

    # === Cast numerical variables to float (except target) ===
    print("Casting numerical variables to float...")
    for col in df.columns:
        if col != "target":
            df[col] = df[col].astype(float)

    # Ensure target is float as well
    df["target"] = df["target"].astype(float)

    cols = list(df.columns)
    cols.pop(cols.index("target"))
    cols.append("target")
    df = df[cols]

    # === Handle large datasets (> 1 million rows) ===
    n_obs = len(df)
    print(f"Dataset has {n_obs:,} rows.")
    if n_obs > 1_000_000:
        print("Handling large dataset...")
        # Sort rows by target ascending
        df = df.sort_values(by="target", ascending=True)
        # If lowest target value is 0, remove excess zero rows
        min_target = df["target"].iloc[0]
        if min_target == 0.0:
            excess = n_obs - 1_000_000
            zero_rows = df[df["target"] == 0.0]
            if len(zero_rows) > excess:
                print(f"Removing {excess:,} rows with zero target...")
                df = df.iloc[excess:]
    else:
        print("Dataset has 1 million rows or fewer, no trimming/splitting performed.")


    # Random shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # Split into two sets of 500k rows each
    train = df.iloc[:500_000].copy()
    test = df.iloc[500_000:1_000_000].copy()

    # Save as CSV
    train.to_csv(f"../datasets/{dataset_name}_train.csv", index=False)
    test.to_csv(f"../datasets/{dataset_name}_test.csv", index=False)
    print("Train and test sets saved as train.csv and test.csv")

