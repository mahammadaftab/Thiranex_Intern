import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style="whitegrid")

# --- Configuration ---
csv_file_path = "raw_data.csv"  # Update this file name if needed
output_folder = "output"

os.makedirs(output_folder, exist_ok=True)

print("Loading dataset...")
try:
    df = pd.read_csv(csv_file_path)
except FileNotFoundError:
    raise FileNotFoundError(
        f"Dataset not found. Place the CSV file in Task 3 and update csv_file_path if needed.\nExpected path: {csv_file_path}"
    )

print(f"Loaded dataset with {df.shape[0]} rows and {df.shape[1]} columns")
print("\nData info:")
print(df.info())

# --- Basic summary ---
summary = df.describe(include="all")
print("\nData summary:")
print(summary)

# --- Missing values ---
missing = df.isna().sum()
missing = missing[missing > 0]
print("\nMissing values by column:")
print(missing if not missing.empty else "No missing values found")

# --- Duplicate rows ---
duplicate_count = df.duplicated().sum()
print(f"\nDuplicate rows found: {duplicate_count}")

# --- Column types ---
numeric_columns = df.select_dtypes(include=["number"]).columns.tolist()
category_columns = df.select_dtypes(include=["object", "category", "string"]).columns.tolist()
print(f"\nNumeric columns: {numeric_columns}")
print(f"Categorical columns: {category_columns}")

# --- Save text report ---
report_path = os.path.join(output_folder, "eda_report.txt")
with open(report_path, "w", encoding="utf-8") as report_file:
    report_file.write("Exploratory Data Analysis Report\n")
    report_file.write("===============================\n")
    report_file.write(f"Rows: {df.shape[0]}\n")
    report_file.write(f"Columns: {df.shape[1]}\n")
    report_file.write(f"Duplicate rows: {duplicate_count}\n")
    report_file.write("\nMissing values by column:\n")
    if missing.empty:
        report_file.write("No missing values found\n")
    else:
        for col, count in missing.items():
            report_file.write(f"- {col}: {count}\n")
    report_file.write("\nNumeric columns:\n")
    for col in numeric_columns:
        report_file.write(f"- {col}\n")
    report_file.write("\nCategorical columns:\n")
    for col in category_columns:
        report_file.write(f"- {col}\n")
    report_file.write("\nSummary statistics:\n")
    report_file.write(summary.to_string())

print(f"EDA report saved to {report_path}")

# --- Visualizations ---
print("\nCreating charts...")

if numeric_columns:
    corr = df[numeric_columns].corr()
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Numeric Correlation Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, "correlation_matrix.png"))
    plt.close()
    print("Saved correlation matrix")

    for col in numeric_columns[:4]:
        plt.figure(figsize=(8, 5))
        sns.histplot(df[col].dropna(), kde=True, color="steelblue")
        plt.title(f"Distribution of {col}")
        plt.xlabel(col)
        plt.ylabel("Frequency")
        plt.tight_layout()
        plt.savefig(os.path.join(output_folder, f"distribution_{col}.png"))
        plt.close()
    print("Saved numeric distributions")

if category_columns:
    for col in category_columns[:4]:
        counts = df[col].value_counts().nlargest(10)
        plt.figure(figsize=(10, 6))
        sns.barplot(x=counts.values, y=counts.index, palette="viridis")
        plt.title(f"Top values for {col}")
        plt.xlabel("Count")
        plt.ylabel(col)
        plt.tight_layout()
        plt.savefig(os.path.join(output_folder, f"category_counts_{col}.png"))
        plt.close()
    print("Saved categorical count charts")

print("EDA complete. Check the output folder for charts and the report.")
