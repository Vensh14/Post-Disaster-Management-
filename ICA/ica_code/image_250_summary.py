import pandas as pd

csv_path = r"I:\EEE\SEM_6\FYP_EE405\Contextual_Study\Context_labeling.csv"

df = pd.read_csv(csv_path)

print("=" * 60)
print("CONTEXTUAL DATASET SUMMARY")
print("=" * 60)

print(f"\nTotal Images: {len(df)}")


# ==========================================
# DISASTER TYPE DISTRIBUTION
# ==========================================

print("\n" + "=" * 60)
print("DISASTER TYPE DISTRIBUTION")
print("=" * 60)

disaster_columns = [
    "Landslide",
    "fallen_Tree",
    "Struc_Damage",
    "Garbage"
]

for col in disaster_columns:

    count = df[col].sum()
    percentage = count / len(df) * 100

    print(f"{col:20s}: {count:5.1f} ({percentage:5.1f}%)")


# ==========================================
# CONTEXT FEATURE DISTRIBUTION
# ==========================================

context_columns = [
    "Coverage",
    "Visibility",
    "Occlusion",
    "Scene Context",
    "Side",
    "Distance"
]

for col in context_columns:

    print("\n" + "=" * 60)
    print(f"{col.upper()} DISTRIBUTION")
    print("=" * 60)

    counts = df[col].value_counts().sort_index()

    for value, count in counts.items():

        percentage = count / len(df) * 100

        print(
            f"Level {value}: "
            f"{count:5d} images "
            f"({percentage:5.1f}%)"
        )


# ==========================================
# MISSING VALUES
# ==========================================

print("\n" + "=" * 60)
print("MISSING VALUES")
print("=" * 60)

missing = df.isnull().sum()

for col, count in missing.items():

    if count > 0:
        print(f"{col:20s}: {count}")


print("\n" + "=" * 60)
print("SUMMARY COMPLETED")
print("=" * 60)