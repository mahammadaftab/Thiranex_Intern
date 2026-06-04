import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style="whitegrid")

# --- Configuration ---
csv_file_path = "raw_data.csv"  # Update with your dataset file name
output_folder = "output"

os.makedirs(output_folder, exist_ok=True)

# --- Load data ---
print("Loading dataset...")
try:
    df = pd.read_csv(csv_file_path)
except FileNotFoundError:
    raise FileNotFoundError(
        f"Dataset not found. Place the raw CSV file in the Task 1 folder and update csv_file_path.\nExpected path: {csv_file_path}"
    )

print(f"Loaded dataset with {df.shape[0]} rows and {df.shape[1]} columns")

# --- Initial summary ---
print("\nInitial data summary:")
print(df.info())
print(df.describe(include="all"))

# --- Remove duplicates ---
initial_rows = len(df)
df = df.drop_duplicates()
removed_duplicates = initial_rows - len(df)
print(f"Removed {removed_duplicates} duplicate rows")

# --- Missing value handling ---
missing_summary = df.isna().sum()
print("\nMissing values by column:")
print(missing_summary[missing_summary > 0])

# Example strategy: fill numeric columns with median, categorical with mode
for col in df.columns:
    if df[col].isna().any():
        if df[col].dtype.kind in "biufc":
            median_value = df[col].median()
            df[col] = df[col].fillna(median_value)
            print(f"Filled missing numeric values in '{col}' with median = {median_value}")
        else:
            mode_value = df[col].mode(dropna=True)
            if not mode_value.empty:
                df[col] = df[col].fillna(mode_value[0])
                print(f"Filled missing categorical values in '{col}' with mode = {mode_value[0]}")

# --- Outlier detection and removal using IQR ---
numeric_columns = df.select_dtypes(include=["number"]).columns.tolist()
rows_after_duplicates = len(df)
removed_outliers = 0
print(f"\nNumeric columns for outlier detection: {numeric_columns}")

if numeric_columns:
    outlier_filter = pd.Series(True, index=df.index)
    for col in numeric_columns:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        in_range = df[col].between(lower, upper)
        outlier_filter &= in_range
        print(f"Column '{col}': lower={lower:.2f}, upper={upper:.2f}, outliers={len(df) - in_range.sum()}")

    cleaned_df = df[outlier_filter].copy()
    removed_outliers = len(df) - len(cleaned_df)
    print(f"Removed {removed_outliers} rows containing numeric outliers")
    df = cleaned_df
else:
    print("No numeric columns found for outlier detection")

# --- Save a clean copy ---
cleaned_path = os.path.join(output_folder, "cleaned_data.csv")
df.to_csv(cleaned_path, index=False)
print(f"Cleaned data saved to {cleaned_path}")

# --- Visualization examples ---
print("\nCreating visualization charts...")

if numeric_columns:
    for col in numeric_columns[:3]:
        plt.figure(figsize=(8, 5))
        sns.histplot(df[col], kde=True, color="steelblue")
        plt.title(f"Distribution of {col}")
        plt.xlabel(col)
        plt.ylabel("Frequency")
        plt.tight_layout()
        plt.savefig(os.path.join(output_folder, f"distribution_{col}.png"))
        plt.close()

    correlation = df[numeric_columns].corr()
    plt.figure(figsize=(10, 8))
    sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, "correlation_matrix.png"))
    plt.close()
    print("Saved numeric distribution charts and correlation heatmap")
else:
    print("Skipping numeric visualizations because no numeric columns were found")

# --- Dashboard summary file ---
summary_path = os.path.join(output_folder, "data_summary.txt")
with open(summary_path, "w", encoding="utf-8") as summary_file:
    summary_file.write("Data Cleaning & Visualization Summary\n")
    summary_file.write("===============================\n")
    summary_file.write(f"Original rows: {initial_rows}\n")
    summary_file.write(f"Rows after duplicate removal: {rows_after_duplicates}\n")
    summary_file.write(f"Rows after outlier removal: {len(df)}\n")
    summary_file.write("\nColumns included:\n")
    for col in df.columns:
        summary_file.write(f"- {col}\n")

print(f"Summary report saved to {summary_path}")
print("Task complete. Review the output folder for cleaned data and charts.")
