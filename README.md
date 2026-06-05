# Advanced Exploratory Data Analysis Project

An advanced exploratory data analysis project that turns a raw retail commerce dataset into a structured analytical report with statistical summaries, visual diagnostics, customer segmentation, anomaly detection, and automated insight extraction.

## Project Objective

Explore a realistic retail dataset to identify revenue patterns, profitability drivers, correlations, behavioral segments, unusual orders, and business-ready conclusions.

## What Makes It Advanced

- Data quality audit for duplicates, missing values, invalid records, and capped outliers
- Statistical profiling with percentile summaries
- Correlation matrix and strongest-pair extraction
- Revenue and profit trend analysis
- Discount-band profitability analysis
- Product Pareto analysis
- Monthly category heatmap
- K-Means customer/order segmentation
- PCA projection for hidden structure discovery
- Isolation Forest anomaly watchlist
- Automated executive insights exported to JSON
- Self-contained HTML report

## Repository Structure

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
requirements.txt
README.md
```

## Run The Project

```powershell
python src\advanced_eda.py
```

Open:

```text
outputs\advanced_eda_report.html
```

## Analytical Flow

1. Generate a realistic retail dataset with intentional quality issues.
2. Clean duplicates, missing values, inconsistent categories, and outliers.
3. Create business features such as profit margin, discount band, customer value score, month, and weekday.
4. Profile distributions and summary statistics.
5. Analyze correlations and strongest numerical relationships.
6. Build visual evidence for revenue, profit, discount, loyalty, and product concentration.
7. Use clustering to discover behavior-based segments.
8. Use PCA to visualize latent structure.
9. Use anomaly detection to flag suspicious or unusual records.
10. Generate a structured HTML report.

## Outputs To Review

- `outputs/advanced_eda_report.html`
- `outputs/insights.json`
- `outputs/segment_profiles.csv`
- `outputs/anomaly_watchlist.csv`
- `outputs/strongest_correlations.csv`

## Portfolio Value

This project demonstrates analytical thinking beyond basic charts. It shows how to profile data quality, discover patterns, extract insight tables, and convert exploratory work into a professional report.
