import pandas as pd

# ============================================================
# 1. File paths
# ============================================================

input_csv = r"I:\EEE\FYP_EE405\Contextual_Study\Context_labeling_0_1_2.csv"

output_csv = r"I:\EEE\FYP_EE405\Contextual_Study\792_images_distribution_table_class_changed_final.csv"


# ============================================================
# 2. Read CSV
# ============================================================

df = pd.read_csv(input_csv)

print("Total images:", len(df))


# ============================================================
# 3. Categories
# ============================================================

categories = [
    "Landslide",
    "fallen_Tree",
    "Struc_Damage",
    "Garbage",
    "Coverage",
    "Visibility",
    "Occlusion",
    "Scene Context",
    "Side",
    "Distance"
]


# ============================================================
# 4. Create table
# ============================================================

distribution_table = []

for category in categories:

    row = {
        "Category": category,
        "0": (df[category] == 0).sum(),
        "1": (df[category] == 1).sum(),
        "2": (df[category] == 2).sum(),
        "3": (df[category] == 3).sum()
    }

    distribution_table.append(row)


# ============================================================
# 5. Convert to DataFrame
# ============================================================

distribution_df = pd.DataFrame(distribution_table)


# ============================================================
# 6. Display table
# ============================================================

print("\n================ DISTRIBUTION TABLE ================\n")

print(distribution_df.to_string(index=False))


# ============================================================
# 7. Save table
# ============================================================

distribution_df.to_csv(output_csv, index=False)

print("\nTable saved to:")
print(output_csv)