# Customer Segmentation & Churn Prediction

End-to-end ML system for customer analytics built on
the IBM Telco Churn dataset.

## Features
- K-Means & DBSCAN customer segmentation
- Churn prediction using Random Forest (~84% AUC)
- Customer LTV estimation per segment
- Interactive Streamlit web app

## Tech Stack
Python · pandas · scikit-learn · matplotlib · Streamlit

## 🚀 Live Demo
**[customer-segmentation-churn-prediction.streamlit.app](https://customer-segmentation-churn-prediction.streamlit.app)**

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app/app.py
```

## Dataset
Download from Kaggle:
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

Place as: `data/telco_churn.csv`

## Project Structure
```
├── data/                  ← Dataset (not tracked by git)
├── notebooks/             ← EDA, Segmentation, Churn notebooks
├── src/                   ← Core Python modules
├── app/                   ← Streamlit deployment
├── outputs/               ← Saved plots
├── models/                ← Trained model (.pkl)
├── requirements.txt
└── README.md
```

## Notebooks
1. `01_eda.ipynb` — Exploratory Data Analysis
2. `02_segmentation.ipynb` — Customer Segmentation (K-Means & DBSCAN)
3. `03_churn_prediction.ipynb` — Churn Model Training & Evaluation

## Deployment
Deployed on Streamlit Cloud:
- Push to GitHub
- Go to [share.streamlit.io](https://share.streamlit.io)
- Select repo → set main file as `app/app.py`
- Deploy
