import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# 1. PATHS
# ============================================================

CSV_PATH = r"I:\EEE\FYP_EE405\Contextual_Study\Context_labeling_0_1_2.csv"

OUTPUT_FOLDER = r"I:\EEE\FYP_EE405\Contextual_Study\Context_Heatmaps"


# Create output folder
os.makedirs(
    OUTPUT_FOLDER,
    exist_ok=True
)


# ============================================================
# 2. CATEGORIES
# ============================================================

# Binary disaster-related categories
DISASTER_CATEGORIES = [
    "Landslide",
    "fallen_Tree",
    "Struc_Damage",
    "Garbage"
]


# Context categories
CONTEXT_CATEGORIES = [
    "Coverage",
    "Visibility",
    "Occlusion",
    "Scene Context",
    "Side",
    "Distance"
]


# Context classes
CONTEXT_CLASSES = [0, 1, 2]


# ============================================================
# 3. READ CSV
# ============================================================

df = pd.read_csv(CSV_PATH)


print("Dataset shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())


# ============================================================
# 4. CHECK REQUIRED COLUMNS
# ============================================================

required_columns = (
    DISASTER_CATEGORIES +
    CONTEXT_CATEGORIES
)


for column in required_columns:

    if column not in df.columns:

        raise ValueError(
            f"Column not found in CSV: {column}"
        )


# ============================================================
# 5. CREATE HEATMAP FOR EACH CONTEXT
# ============================================================

for context in CONTEXT_CATEGORIES:

    print("\n")
    print("=" * 60)

    print(
        "Creating heatmap for:",
        context
    )

    print("=" * 60)


    # --------------------------------------------------------
    # Create empty table
    # --------------------------------------------------------

    percentage_table = pd.DataFrame(
        index=DISASTER_CATEGORIES,
        columns=CONTEXT_CLASSES,
        dtype=float
    )


    # --------------------------------------------------------
    # Calculate percentages
    # --------------------------------------------------------

    for disaster in DISASTER_CATEGORIES:

        # Select only images where this disaster is present
        disaster_df = df[
            df[disaster] == 1
        ].copy()


        # Total number of images for this disaster
        total_images = len(disaster_df)


        if total_images == 0:

            percentage_table.loc[
                disaster
            ] = 0

            continue


        # Count each context class
        counts = (
            disaster_df[context]
            .value_counts()
            .reindex(
                CONTEXT_CLASSES,
                fill_value=0
            )
        )


        # Convert counts to percentages
        percentages = (
            counts / total_images
        ) * 100


        percentage_table.loc[
            disaster
        ] = percentages.values


    # --------------------------------------------------------
    # Convert to numeric
    # --------------------------------------------------------

    percentage_table = (
        percentage_table
        .astype(float)
    )


    # --------------------------------------------------------
    # Print table
    # --------------------------------------------------------

    print(
        "\nPercentage table:"
    )

    print(
        percentage_table.round(2)
    )


    # ========================================================
    # CREATE HEATMAP
    # ========================================================

    plt.figure(
        figsize=(7, 5)
    )


    sns.heatmap(
        percentage_table,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        vmin=0,
        vmax=100,
        linewidths=0.5,
        cbar_kws={
            "label": "Percentage (%)"
        }
    )


    # --------------------------------------------------------
    # Labels
    # --------------------------------------------------------

    plt.xlabel(
        f"{context} Class"
    )

    plt.ylabel(
        "Disaster Category"
    )


    plt.title(
        f"{context} Distribution Across Disaster Categories"
    )


    plt.tight_layout()


    # ========================================================
    # SAVE HEATMAP
    # ========================================================

    # Replace spaces with underscores for filename
    file_context = context.replace(
        " ",
        "_"
    )


    output_path = os.path.join(
        OUTPUT_FOLDER,
        f"{file_context}_heatmap.png"
    )


    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )


    plt.close()


    print(
        "Saved:",
        output_path
    )


print("\n")
print("=" * 60)
print("ALL HEATMAPS CREATED SUCCESSFULLY")
print("=" * 60)

print(
    "\nOutput folder:",
    OUTPUT_FOLDER
)