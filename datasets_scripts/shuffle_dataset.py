import pandas as pd
import os

with open('random_seeds.txt', 'r') as f:
    # THE ACTUAL SEED TO BE USED IS LOCATED AT POSITION seed_index - 1 SINCE seed_index IS AN INDEX THAT STARTS FROM 1
    all_actual_seeds = [int(curr_actual_seed_as_str) for curr_actual_seed_as_str in f.readlines()]

# === User settings ===
l = [
    ("../datasets/1191_BNG_pbc_train.csv", "1191_BNG_pbc"),
    ("../datasets/1196_BNG_pharynx_train.csv", "1196_BNG_pharynx"),
    ("../datasets/1595_poker_train.csv", "1595_poker"),
    ("../datasets/215_2dplanes_train.csv", "215_2dplanes"),
    ("../datasets/344_mv_train.csv", "344_mv"),
    ("../datasets/564_fried_train.csv", "564_fried"),
    ("../datasets/1193_BNG_lowbwt_train.csv", "1193_BNG_lowbwt"),
    ("../datasets/537_houses_train.csv", "537_houses"),
    ("../datasets/1199_BNG_echoMonths_train.csv", "1199_BNG_echoMonths")
]
# =============================================================================================
seeds = all_actual_seeds[:30]       # list of random seeds
sizes = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10_000, 20_000, 50_000, 100_000, 200_000, 500_000]  # list of dataset sizes

for dataset_path, dataset_name in l:
    # === Load dataset once to avoid re-reading from disk ===
    print(f"Loading dataset {dataset_path}...")
    df = pd.read_csv(dataset_path)

    # Extract filename and extension
    base, ext = os.path.splitext(dataset_path)

    # === Iterate over seeds and sizes ===
    for i, seed in enumerate(seeds, 0):
        for size in sizes:
            print(f"Processing seed={seed}, size={size}...")

            # Shuffle with the given seed
            shuffled = df.sample(frac=1, random_state=seed).reset_index(drop=True)

            # Retain only the first "size" rows
            subset = shuffled.iloc[:size].copy()

            # Output file name
            out_path = f"{base}_seed{i}_size{size}{ext}"

            # Save to CSV
            subset.to_csv(out_path, index=False)
            print(f"Saved {out_path}")

    print("All datasets generated successfully.")

