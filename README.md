# 🚲 Urban Mobility Demand Predictor

An end-to-end Machine Learning project that predicts hourly bicycle rental demand using weather, time, and seasonal information.

🔗 **Live App:** [Urban Mobility Demand Predictor](https://urban-mobility-demand-predictor.streamlit.app/)

## Project Overview

This project uses the Seoul Bike Sharing Demand dataset from the UCI Machine Learning Repository to develop a supervised regression model for predicting hourly bicycle rental demand.

The aim is to understand how weather conditions, time-related patterns, and seasonal factors influence bicycle rental demand and to build a practical prediction application.

## Dataset

**Seoul Bike Sharing Demand Dataset**

- Source: UCI Machine Learning Repository
- Observations: 8,760 hourly records
- Period: December 2017 – November 2018
- Target: Rented bicycle count

[View Dataset](https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand)

## Technologies Used

- **Programming:** Python
- **Data Processing:** Pandas, NumPy
- **Data Visualization:** Matplotlib
- **Machine Learning:** Scikit-learn
- **Application Development:** Streamlit
- **Model Storage:** Joblib

## Machine Learning Workflow

1. Exploratory Data Analysis (EDA)
2. Data Cleaning and Preprocessing
3. Feature Engineering
4. Chronological 80:20 Train-Test Split
5. Linear Regression Baseline
6. Random Forest and Gradient Boosting Models
7. Model Comparison and Hyperparameter Tuning
8. TimeSeriesSplit Cross-Validation (3 splits)
9. Model Evaluation and Feature Importance
10. Streamlit Application Development

### Preventing Data Leakage

During model tuning, I identified that fitting preprocessing steps before cross-validation could introduce data leakage.

To address this, I combined preprocessing and the Random Forest model into a single pipeline and used three-split TimeSeriesSplit cross-validation.

This ensured that preprocessing was fitted separately within each training fold rather than using information from its validation fold.

## Model Performance

After comparing the evaluated models, the Random Forest pipeline achieved the following results on the chronological holdout test set:

| Evaluation Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 216.92 |
| Root Mean Squared Error (RMSE) | 316.12 |
| R² Score | 0.7343 |

The evaluation was performed on the held-out test data, which was kept separate from model training and cross-validation.

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/musadiq1008-a11y/urban-mobility-demand-predictor.git
cd urban-mobility-demand-predictor
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit application

```bash
python -m streamlit run app/streamlit_app.py
```

## Project Structure

```text
urban-mobility-demand-predictor/
│
├── app/
├── data/
│   └── raw/
├── models/
├── notebooks/
├── src/
│
├── .gitignore
├── README.md
└── requirements.txt
```

## Limitations

- The model was trained on historical Seoul bike-sharing data from December 2017 to November 2018.
- Predictions are estimates and may not represent current real-world demand.
- Model performance depends on the quality and representativeness of the input data.
- Patterns observed in Seoul may not directly generalize to other cities.

## Author

**Musadiq**

Computer Science Undergraduate | Machine Learning | Data Science

[GitHub](https://github.com/musadiq1008-a11y) |
[LinkedIn](https://www.linkedin.com/in/musadiq-ml)
