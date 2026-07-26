# Lab 02 - Machine Learning Foundations (23CSE301)

Solutions for Lab Session 02 of the Machine Learning course (23CSE301), covering
linear algebra, statistics, classification, similarity measures, data imputation,
and normalization on three datasets: Purchase Data, IRCTC Stock Price, and the
UCI Thyroid dataset.

## What's Implemented

| Task | Description |
|------|-------------|
| A1 | Matrix rank and product cost estimation using pseudo-inverse |
| A2 | RICH/POOR customer classification using a Decision Tree |
| A3 | Custom mean/variance functions vs NumPy, sample vs population mean, stock profit/loss probabilities, scatter plot |
| A4 | Thyroid dataset exploration - stats and missing value summary |
| A5 | Jaccard Coefficient (JC) and Simple Matching Coefficient (SMC) on binary attributes |
| A6 | Cosine similarity on full feature vectors |
| A7 | Pairwise similarity heatmaps (JC, SMC, Cosine) for first 20 records |
| A8 | Missing value imputation (mean / median / mode) |
| A9 | Min-Max normalization of numeric attributes |
| O1 | Square sub-matrix cost verification |

## Project Structure

```
.
├── lab_2_ml.py              # main analysis script
├── irctc_scatter_plot.png   # A3 output
├── similarity_heatmaps.png  # A7 output
└── README.md
```

## Requirements

```
pandas
numpy
seaborn
matplotlib
scikit-learn
```

Install with:
```bash
pip install pandas numpy seaborn matplotlib scikit-learn
```

## How to Run

1. Place `Lab Session Data.xlsx` in the same folder as the script (or update the
   `excel_file` path at the top of `main()` in `lab_2_ml.py`).
2. Run:
```bash
python lab_2_ml.py
```
3. Output plots are saved as PNG files in the same folder the paths point to.

## Data Source

`Lab Session Data.xlsx`, provided as part of the course lab material, containing:
- **Purchase data** - candies/mangoes/milk purchase records with payments
- **IRCTC Stock Price** - daily stock price and change % data
- **thyroid0387_UCI** - UCI thyroid disease dataset
- **marketing_campaign** - customer marketing data (optional section, not used here)

## Notes

- The Excel data file is intentionally excluded from version control (see `.gitignore`)
  since it's provided course material, not original work.
