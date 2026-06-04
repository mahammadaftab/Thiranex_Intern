import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    roc_curve,
)

sns.set(style="whitegrid")

# --- Configuration ---
csv_file_path = "raw_data.csv"  # Update with your dataset file name
# Change this to the column you want to predict, for example 'status' or 'request_type'
target_column = "status"
output_folder = "output"

os.makedirs(output_folder, exist_ok=True)

print("Loading dataset...")
try:
    df = pd.read_csv(csv_file_path)
except FileNotFoundError:
    raise FileNotFoundError(
        f"Dataset not found. Place the CSV file in Task 2 and update csv_file_path if needed.\nExpected path: {csv_file_path}"
    )

print(f"Loaded dataset with {df.shape[0]} rows and {df.shape[1]} columns")
if target_column not in df.columns:
    raise ValueError(
        f"Target column '{target_column}' not found. Update target_column in the script.\n"
        f"Available columns: {list(df.columns)}"
    )

print("\nInitial data summary:")
print(df.info())
print(df.describe(include="all"))

# --- Split features and target ---
x = df.drop(columns=[target_column])
y = df[target_column]

# --- Identify column types ---
numeric_features = x.select_dtypes(include=["number"]).columns.tolist()
category_features = x.select_dtypes(include=["object", "category", "string"]).columns.tolist()
print(f"Numeric features: {numeric_features}")
print(f"Categorical features: {category_features}")

# --- Preprocessing pipelines ---
numeric_pipeline = Pipeline(
    [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)
category_pipeline = Pipeline(
    [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
)
preprocessor = ColumnTransformer(
    [
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", category_pipeline, category_features),
    ],
    remainder="drop",
)

# --- Train/test split ---
print("\nSplitting data into train and test sets...")
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.25, random_state=42, stratify=y if y.dtype == "object" or y.dtype.name == "category" else None
)
print(f"Training samples: {x_train.shape[0]}, Test samples: {x_test.shape[0]}")

# --- Model selection ---
if pd.api.types.is_numeric_dtype(y):
    print("Detected regression target")
    model = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )
else:
    print("Detected classification target")
    model = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(random_state=42, n_estimators=100)),
        ]
    )

# --- Train model ---
print("Training model...")
model.fit(x_train, y_train)
print("Model training complete")

# --- Predict and evaluate ---
y_pred = model.predict(x_test)

summary_path = os.path.join(output_folder, "model_summary.txt")
with open(summary_path, "w", encoding="utf-8") as summary_file:
    summary_file.write("Predictive Modeling Summary\n")
    summary_file.write("============================\n")
    summary_file.write(f"Model type: {'Regression' if pd.api.types.is_numeric_dtype(y) else 'Classification'}\n")
    summary_file.write(f"Target column: {target_column}\n")
    summary_file.write(f"Training rows: {x_train.shape[0]}\n")
    summary_file.write(f"Test rows: {x_test.shape[0]}\n")

    if pd.api.types.is_numeric_dtype(y):
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = mse ** 0.5
        r2 = r2_score(y_test, y_pred)
        summary_file.write(f"MAE: {mae:.4f}\n")
        summary_file.write(f"MSE: {mse:.4f}\n")
        summary_file.write(f"RMSE: {rmse:.4f}\n")
        summary_file.write(f"R2: {r2:.4f}\n")
        print("Regression evaluation complete")

        plt.figure(figsize=(8, 6))
        plt.scatter(y_test, y_pred, alpha=0.7)
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
        plt.xlabel("Actual")
        plt.ylabel("Predicted")
        plt.title("Actual vs Predicted")
        plt.tight_layout()
        plt.savefig(os.path.join(output_folder, "regression_actual_vs_predicted.png"))
        plt.close()
    else:
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, zero_division=0)
        summary_file.write(f"Accuracy: {accuracy:.4f}\n")
        summary_file.write("\nClassification Report:\n")
        summary_file.write(report)
        print("Classification evaluation complete")

        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
        plt.title("Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.tight_layout()
        plt.savefig(os.path.join(output_folder, "confusion_matrix.png"))
        plt.close()

        if hasattr(model.named_steps["classifier"], "predict_proba"):
            y_prob = model.predict_proba(x_test)
            if y_prob.shape[1] == 2:
                positive_label = model.named_steps["classifier"].classes_[1]
                y_true_binary = (y_test == positive_label).astype(int)
                auc = roc_auc_score(y_true_binary, y_prob[:, 1])
                summary_file.write(f"ROC AUC: {auc:.4f}\n")
                fpr, tpr, _ = roc_curve(y_true_binary, y_prob[:, 1])
                plt.figure(figsize=(8, 6))
                plt.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
                plt.plot([0, 1], [0, 1], "k--")
                plt.xlabel("False Positive Rate")
                plt.ylabel("True Positive Rate")
                plt.title("ROC Curve")
                plt.legend(loc="lower right")
                plt.tight_layout()
                plt.savefig(os.path.join(output_folder, "roc_curve.png"))
                plt.close()

print(f"Summary report saved to {summary_path}")
print("Modeling task complete. Review the output folder for results and charts.")
