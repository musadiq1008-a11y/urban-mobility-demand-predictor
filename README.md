# 🚲 Urban Mobility Demand Predictor

An end-to-end Machine Learning project that predicts hourly bicycle rental demand using weather, time and seasonal information.

## Project Overview

This project uses the Seoul Bike Sharing Demand dataset to build a supervised regression model for predicting hourly bicycle rental demand.

The objective is to explore how environmental and temporal factors influence bicycle rental patterns and develop a practical prediction application.

## Technologies Used

- Python
- Pandas & NumPy
- Matplotlib
- Scikit-learn
- Streamlit
- Joblib

## Machine Learning Workflow

1. Exploratory Data Analysis
2. Data Cleaning and Preprocessing
3. Feature Engineering
4. Time-based Train-Test Split
5. Linear Regression Baseline
6. Random Forest and Gradient Boosting
7. Hyperparameter Tuning
8. Model Evaluation
9. Feature Importance
10. Model Deployment using Streamlit

## Model Performance

Final Random Forest Pipeline:

| Metric | Result |
|---|---:|
| MAE | 216.92 |
| RMSE | 316.12 |
| R² Score | 0.7343 |

Evaluation was performed on a chronological holdout test set.

## Dataset

Seoul Bike Sharing Demand Dataset:

https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand

## Run Locally

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python -m streamlit run app/streamlit_app.py
```

## Project Structure

```text
Urban-Mobility-Demand-Predictor/
├── app/
├── data/
├── models/
├── notebooks/
├── README.md
├── requirements.txt
└── .gitignore
```

## Limitations

- The model was trained on historical Seoul bike-sharing data from December 2017 to November 2018.
- Predictions are estimates and may not represent current real-world demand.
- Model performance depends on the quality and representativeness of input data.

## Author

Independent Machine Learning portfolio project.