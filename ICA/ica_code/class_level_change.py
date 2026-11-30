import pandas as pd

# ============================================================
# 1. File paths
# ============================================================

input_csv = r"I:\EEE\FYP_EE405\Contextual_Study\Context_labeling.csv"

output_csv = r"I:\EEE\FYP_EE405\Contextual_Study\Context_labeling_zeros_to_ones.csv"


# ============================================================
# 2. Read the dataset
# ============================================================

df = pd.read_csv(input_csv)

print("Total images:", len(df))


# ============================================================
# 3. Categories to modify
# ============================================================

categories = [
    "Coverage",
    "Visibility",
    "Occlusion",
    "Scene Context"
    
]


# ============================================================
# 4. Count zeros before changing
# ============================================================

print("\nZeros before modification:")

for category in categories:
    zero_count = (df[category] == 0).sum()
    print(f"{category}: {zero_count}")


# ============================================================
# 5. Change 0 → 1
# ============================================================

for category in categories:
    df[category] = df[category].replace(0, 1)


# ============================================================
# 6. Count zeros and ones after modification
# ============================================================

print("\nDistribution after modification:")

for category in categories:
    print(f"\n{category}")
    print(df[category].value_counts().sort_index())


# ============================================================
# 7. Save modified dataset
# ============================================================

df.to_csv(output_csv, index=False)

print("\nModified dataset saved to:")
print(output_csv)