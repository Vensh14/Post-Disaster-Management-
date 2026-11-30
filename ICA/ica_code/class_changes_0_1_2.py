import pandas as pd

# ============================================================
# 1. File paths
# ============================================================

input_csv = r"I:\EEE\FYP_EE405\Contextual_Study\Context_labeling_zeros_to_ones.csv"

output_csv = r"I:\EEE\FYP_EE405\Contextual_Study\Context_labeling_0_1_2.csv"


# ============================================================
# 2. Read dataset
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
# 4. Change labels
#
# 1 → 0
# 2 → 1
# 3 → 2
# ============================================================

for category in categories:
    df[category] = df[category].replace({
        1: 0,
        2: 1,
        3: 2
    })


# ============================================================
# 5. Display new distributions
# ============================================================

print("\nNew distributions:")

for category in categories:
    print(f"\n{category}")
    print(df[category].value_counts().sort_index())


# ============================================================
# 6. Save new CSV
# ============================================================

df.to_csv(output_csv, index=False)

print("\nModified dataset saved to:")
print(output_csv)