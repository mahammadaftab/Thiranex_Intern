# Task 4: Real-world Data Project (Finance, Health, or Retail)

Work on a domain-specific dataset for applied learning.

## Project Overview

This task gives you a real-world data project template using domain data such as finance, health, or retail.

Key features:
- Choose a dataset (stock prices, patient records, or sales data)
- Perform end-to-end data analysis or prediction
- Present findings with visualizations and conclusions

## Expected Outcome

You will learn:
- Applying data science to domain-specific problems
- End-to-end workflow from raw dataset to insights
- Storytelling with charts and result summaries

## Folder Contents

- `real_world_project.py`: Python script for data loading, analysis, and reporting
- `requirements.txt`: Python dependencies for the task

## How to Use

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Place your dataset in the `Task 4` folder, for example `domain_data.csv`.
   - A sample `domain_data.csv` is included for quick testing.
3. Update `csv_file_path` and `task_type` inside `real_world_project.py` if needed.
4. Run the script:
   ```bash
   python real_world_project.py
   ```

## Notes

- `task_type` can be `analysis` or `prediction`.
- For prediction, update `target_column` to the variable you want to forecast.
- The script saves charts and a summary report to the `output` folder.
