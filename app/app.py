import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.preprocess import load_and_clean
from src.segmentation import build_rfm, scale_features, run_kmeans

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Customer Segmentation & Churn Predictor")
st.markdown("Built with Python · scikit-learn · Streamlit")


# Load model
@st.cache_resource
def load_model():
    model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'churn_model.pkl')
    with open(model_path, 'rb') as f:
        return pickle.load(f)


model = load_model()

# Sidebar inputs
st.sidebar.header("Enter Customer Details")

tenure         = st.sidebar.slider("Tenure (months)", 0, 72, 12)
monthly        = st.sidebar.slider("Monthly Charges ($)", 18, 120, 65)
total          = st.sidebar.number_input("Total Charges ($)",
                                          value=float(tenure * monthly))
contract       = st.sidebar.selectbox("Contract Type",
                    ["Month-to-month", "One year", "Two year"])
internet       = st.sidebar.selectbox("Internet Service",
                    ["DSL", "Fiber optic", "No"])
payment        = st.sidebar.selectbox("Payment Method",
                    ["Electronic check", "Mailed check",
                     "Bank transfer", "Credit card"])
paperless      = st.sidebar.checkbox("Paperless Billing", value=True)
senior         = st.sidebar.checkbox("Senior Citizen", value=False)


# Build input row
def build_input():
    row = {
        'gender': 1, 'SeniorCitizen': int(senior),
        'Partner': 0, 'Dependents': 0,
        'tenure': tenure, 'PhoneService': 1,
        'MultipleLines': 0, 'OnlineSecurity': 0,
        'OnlineBackup': 0, 'DeviceProtection': 0,
        'TechSupport': 0, 'StreamingTV': 0,
        'StreamingMovies': 0, 'PaperlessBilling': int(paperless),
        'MonthlyCharges': monthly, 'TotalCharges': total,
        'Contract_One year': int(contract == "One year"),
        'Contract_Two year': int(contract == "Two year"),
        'InternetService_Fiber optic': int(internet == "Fiber optic"),
        'InternetService_No': int(internet == "No"),
        'PaymentMethod_Credit card (automatic)':
            int(payment == "Credit card"),
        'PaymentMethod_Electronic check':
            int(payment == "Electronic check"),
        'PaymentMethod_Mailed check':
            int(payment == "Mailed check"),
    }
    return pd.DataFrame([row])


col1, col2 = st.columns(2)

with col1:
    st.subheader("🔍 Churn Prediction")
    if st.button("Predict Churn Risk", type="primary"):
        input_df = build_input()
        # Align columns with model
        model_cols = model.feature_names_in_
        for c in model_cols:
            if c not in input_df.columns:
                input_df[c] = 0
        input_df = input_df[model_cols]

        proba = model.predict_proba(input_df)[0][1]
        pred  = model.predict(input_df)[0]

        if pred == 1:
            st.error(f"⚠️ High Churn Risk — {proba*100:.1f}% probability")
        else:
            st.success(f"✅ Low Churn Risk — {proba*100:.1f}% probability")

        st.progress(float(proba))

with col2:
    st.subheader("📦 Customer Segment")
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'telco_churn.csv')
    rfm_input = pd.DataFrame([{
        'Recency': tenure,
        'Frequency': monthly,
        'Monetary': total
    }])

    # Load training data to fit scaler
    df_train = load_and_clean(data_path)
    rfm_train = build_rfm(df_train)
    X_scaled_train, scaler = scale_features(rfm_train)
    km = KMeans(n_clusters=4, random_state=42, n_init=10)
    km.fit(X_scaled_train)

    x_in = scaler.transform(rfm_input)
    segment = km.predict(x_in)[0]

    segment_labels = {
        0: "💎 High Value — Long tenure, high spend",
        1: "🌱 New Customer — Short tenure, low spend",
        2: "⚡ Active User — Mid tenure, high charges",
        3: "😴 At Risk — Long tenure, low engagement"
    }
    st.info(f"Segment {segment}: {segment_labels.get(segment, 'Unknown')}")

st.divider()
st.subheader("📈 Dataset Insights")

df = load_and_clean(data_path)
c1, c2, c3 = st.columns(3)
c1.metric("Total Customers", len(df))
c2.metric("Churn Rate", f"{df['Churn'].mean()*100:.1f}%")
c3.metric("Avg Monthly Charges", f"${df['MonthlyCharges'].mean():.0f}")
