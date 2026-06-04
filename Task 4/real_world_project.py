import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import mean_squared_error, accuracy_score, confusion_matrix, classification_report

sns.set(style="whitegrid")

# --- Configuration ---
csv_file_path = "domain_data.csv"  # Update this file name if needed
task_type = "analysis"  # Set 'analysis' or 'prediction'
target_column = "target"  # Update if task_type == 'prediction'
output_folder = "output"

os.makedirs(output_folder, exist_ok=True)

print("Loading dataset...")
try:
    df = pd.read_csv(csv_file_path)
except FileNotFoundError:
    raise FileNotFoundError(
        f"Dataset not found. Place the CSV file in Task 4 and update csv_file_path if needed.\nExpected path: {csv_file_path}"
    )

print(f"Loaded dataset with {df.shape[0]} rows and {df.shape[1]} columns")
print(df.info())
print(df.head())

numeric_columns = df.select_dtypes(include=["number"]).columns.tolist()
category_columns = df.select_dtypes(include=["object", "category", "string"]).columns.tolist()

report_path = os.path.join(output_folder, "real_world_report.txt")
with open(report_path, "w", encoding="utf-8") as report:
    report.write("Real-world Data Project Report\n")
    report.write("===========================\n")
    report.write(f"Task type: {task_type}\n")
    report.write(f"Rows: {df.shape[0]}\n")
    report.write(f"Columns: {df.shape[1]}\n")
    report.write(f"Numeric columns: {numeric_columns}\n")
    report.write(f"Categorical columns: {category_columns}\n")

    if task_type == "analysis":
        report.write("\n--- Analysis Summary ---\n")
        report.write(df.describe(include="all").to_string())

        if numeric_columns:
            corr = df[numeric_columns].corr()
            plt.figure(figsize=(10, 8))
            sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
            plt.title("Numeric Correlation Matrix")
            plt.tight_layout()
            plt.savefig(os.path.join(output_folder, "real_world_correlation.png"))
            plt.close()
            report.write("\nCorrelation matrix saved to output folder.\n")

        for col in numeric_columns[:3]:
            plt.figure(figsize=(8, 5))
            sns.histplot(df[col].dropna(), kde=True)
            plt.title(f"Distribution: {col}")
            plt.savefig(os.path.join(output_folder, f"real_world_dist_{col}.png"))
            plt.close()
            report.write(f"Saved distribution for {col}\n")

        for col in category_columns[:3]:
            counts = df[col].value_counts().nlargest(10)
            plt.figure(figsize=(10, 6))
            sns.barplot(x=counts.values, y=counts.index, palette="viridis")
            plt.title(f"Top values: {col}")
            plt.tight_layout()
            plt.savefig(os.path.join(output_folder, f"real_world_cat_{col}.png"))
            plt.close()
            report.write(f"Saved category counts for {col}\n")

    elif task_type == "prediction":
        if target_column not in df.columns:
            raise ValueError(
                f"Target column '{target_column}' not found. Update target_column in the script.\nAvailable columns: {list(df.columns)}"
            )

        report.write("\n--- Prediction Summary ---\n")
        X = df.drop(columns=[target_column])
        y = df[target_column]

        numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
        X = pd.get_dummies(X, drop_first=True)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42
        )

        if pd.api.types.is_numeric_dtype(y):
            model = LinearRegression()
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)
            mse = mean_squared_error(y_test, predictions)
            report.write(f"Regression MSE: {mse:.4f}\n")

            plt.figure(figsize=(8, 6))
            plt.scatter(y_test, predictions, alpha=0.7)
            plt.xlabel("Actual")
            plt.ylabel("Predicted")
            plt.title("Actual vs Predicted")
            plt.tight_layout()
            plt.savefig(os.path.join(output_folder, "real_world_pred_vs_actual.png"))
            plt.close()

        else:
            model = RandomForestClassifier(random_state=42)
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)
            acc = accuracy_score(y_test, predictions)
            report.write(f"Classification accuracy: {acc:.4f}\n")
            report.write("\nClassification report:\n")
            report.write(classification_report(y_test, predictions, zero_division=0))

            cm = confusion_matrix(y_test, predictions)
            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
            plt.title("Confusion Matrix")
            plt.xlabel("Predicted")
            plt.ylabel("Actual")
            plt.tight_layout()
            plt.savefig(os.path.join(output_folder, "real_world_confusion_matrix.png"))
            plt.close()

    else:
        raise ValueError("task_type must be 'analysis' or 'prediction'")

print(f"Report saved to {report_path}")
print("Real-world data project complete. Check the output folder for charts and report.")
