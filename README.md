# Titanic Dataset — Exploratory Data Analysis, Statistical Analysis & Machine Learning

**Course:** BCS 404 — Introduction to Data Science with Python
**Institution:** Accra Technical University, Department of Computer Science
**Lecturer:** Dr. Joseph Dadzie
**Student:** Patricia Fafa Kuddy
**Academic Year:** 2025/2026 Second Semester

## Project Overview

This project applies a complete data science workflow to the Titanic passenger dataset
(from the [Kaggle Titanic competition](https://www.kaggle.com/competitions/titanic/data)),
covering:

1. **Data Acquisition** — loading and inspecting the raw dataset
2. **Data Cleaning** — handling missing values and duplicates
3. **Data Visualisation** — histograms, bar charts, boxplots, scatter plots, correlation heatmap, pairplot
4. **Statistical Analysis** — descriptive statistics, frequency distributions, correlation analysis
5. **Machine Learning** — a Logistic Regression classifier predicting passenger survival
6. **Discussion & Conclusion** — findings, limitations, and recommendations

## Repository Structure

```
.
├── data/
│   ├── titanic.csv              # Raw dataset (891 passengers, 12 columns)
│   └── titanic_cleaned.csv      # Cleaned dataset after preprocessing
├── notebook/
│   └── Titanic_EDA_ML_Project.ipynb   # Full executed Jupyter Notebook
├── figures/                     # All generated charts (PNG)
├── report/
│   └── Titanic_Project_Report.docx    # Full written report (Word format)
├── analysis.py                  # Standalone Python script version of the analysis
└── README.md
```

## How to Run

1. Clone this repository.
2. Install dependencies:
   ```
   pip install pandas numpy matplotlib seaborn scikit-learn jupyter
   ```
3. Open the notebook:
   ```
   jupyter notebook notebook/Titanic_EDA_ML_Project.ipynb
   ```
   or run the standalone script:
   ```
   python analysis.py
   ```

## Key Results

- **Dataset:** 891 passengers, 12 original attributes
- **Survival rate:** 38.4% survived, 61.6% did not
- **Strongest positive correlation with survival:** `HasCabin` (r ≈ +0.32)
- **Strongest negative correlation with survival:** `Pclass` (r ≈ -0.34)
- **Model:** Logistic Regression
- **Test accuracy:** 80.4% (on a 179-passenger held-out test set)

## Software Used

- Python 3
- Jupyter Notebook
- Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-Learn

## License / Academic Integrity

This project was completed as original coursework for BCS 404 at Accra Technical
University. The Titanic dataset is provided by Kaggle for educational and
competition use.
