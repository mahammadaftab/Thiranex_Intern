# Task 2: Predictive Modeling Using Machine Learning

Build a model to predict outcomes based on given data.

## Project Overview

This task demonstrates a supervised learning workflow using Python and scikit-learn.

Key features:
- Apply algorithms like Linear Regression, Decision Trees, or Random Forest
- Train and test models for accuracy
- Visualize performance using confusion matrices, ROC curves, or regression diagnostics

## Expected Outcome

You will learn:
- Supervised learning model development
- Train/test splitting and evaluation
- Choosing algorithms based on the target type
- Visualizing model results and performance metrics

## Folder Contents

- `model_training.py`: Python script with a generic predictive modeling pipeline
- `requirements.txt`: Python dependencies for the task

## How to Use

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Place your dataset in the `Task 2` folder, for example `raw_data.csv`.
3. Update `csv_file_path` and `target_column` inside `model_training.py` if needed.
4. Run the script:
   ```bash
   python model_training.py
   ```

## Notes

- The script automatically detects whether the target is numeric or categorical.
- For classification, it trains Decision Tree and Random Forest models.
- For regression, it trains a Linear Regression model.
- Review plots and saved output in the `output` folder.
