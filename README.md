# Advanced Exploratory Data Analysis Project

This project performs advanced EDA on a synthetic retail commerce dataset to uncover patterns, trends, correlations, outliers, hidden segments, and key influencing factors.

## What It Includes

- Synthetic raw dataset with realistic data-quality issues
- Data quality audit for missing values, duplicates, and invalid records
- Statistical summaries and distribution analysis
- Revenue, profit, discount, satisfaction, and repeat-customer exploration
- Correlation analysis and strongest relationship extraction
- Product/category Pareto analysis
- Customer segment profiling with K-Means
- PCA projection to reveal hidden structure
- Isolation Forest anomaly detection
- Cohort-style monthly category heatmap
- Structured HTML insight report

## Project Structure

```text
data/
  retail_eda_raw.csv
  retail_eda_clean.csv
outputs/
  advanced_eda_report.html
  data_quality_report.csv
  executive_summary.csv
  correlation_matrix.csv
  strongest_correlations.csv
  segment_profiles.csv
  anomaly_watchlist.csv
  insights.json
  *.png
src/
  advanced_eda.py
```

## Run

```powershell
python src\advanced_eda.py
```

Then open:

```text
outputs\advanced_eda_report.html
```

## Special Advanced Elements

- Automated insight extraction instead of only charts
- Customer segmentation with profile tables
- Anomaly watchlist for suspicious or unusual transactions
- PCA map for latent structure discovery
- Pareto chart to identify products responsible for most revenue
- Structured report that reads like an analytics deliverable
