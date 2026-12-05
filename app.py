import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Telco Churn Predictor", layout="wide")
st.title("Telco Customer Churn Predictor")
st.write("Predict individual customer churn, upload batch CSV files, and inspect top model drivers.")

@st.cache_resource
def load_model():
    return joblib.load("models/churn_pipeline.joblib")

model = load_model()

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    service_cols = [
        "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"
    ]
    if all(col in df.columns for col in service_cols):
        df["TotalServices"] = (df[service_cols] == "Yes").sum(axis=1)

    expected_cols = model.named_steps["preprocessor"].feature_names_in_
    if "AvgMonthlySpend" in expected_cols and "TotalCharges" in df.columns and "tenure" in df.columns:
        df["AvgMonthlySpend"] = df["TotalCharges"] / (df["tenure"] + 1)

    return df

# Create 3 clean tabs
tab1, tab2, tab3 = st.tabs(["Single Customer Prediction", "Batch CSV Upload", "Feature Importance"])

# ==========================================
# TAB 1: SINGLE CUSTOMER PREDICTION
# ==========================================
with tab1:
    with st.form("churn_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.subheader("Demographics")
            gender = st.selectbox("Gender", ["Male", "Female"])
            senior_citizen = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["Yes", "No"])
            tenure = st.slider("Tenure (Months)", min_value=0, max_value=72, value=12)

        with col2:
            st.subheader("Phone & Internet Services")
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
            internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
            online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
            online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
            device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
            tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
            streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
            streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

        with col3:
            st.subheader("Contract & Billing")
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )
            monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=70.0, step=1.0)
            total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=float(tenure * monthly_charges), step=10.0)

        submitted = st.form_submit_button("Predict Churn Risk", type="primary")

    if submitted:
        raw_df = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
        }])

        input_df = engineer_features(raw_df)
        churn_prob = model.predict_proba(input_df)[0][1]
        churn_pred = model.predict(input_df)[0]

        st.divider()
        st.subheader("Prediction Result")
        col_res1, col_res2 = st.columns(2)
        col_res1.metric("Churn Probability", f"{churn_prob * 100:.1f}%")

        if churn_pred == 1:
            col_res2.error("High Risk: Customer is likely to churn.")
        else:
            col_res2.success("Low Risk: Customer is likely to stay.")

# ==========================================
# TAB 2: BATCH CSV UPLOAD
# ==========================================
with tab2:
    st.subheader("Upload Customer CSV for Batch Predictions")
    st.write("Upload a CSV with the same columns as the Telco dataset (e.g., `WA_Fn-UseC_-Telco-Customer-Churn.csv`).")

    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        st.write(f"Loaded **{len(batch_df)}** rows.")

        # Prepare features (drop target/ID columns if present)
        feature_df = batch_df.drop(columns=[c for c in ["customerID", "Churn"] if c in batch_df.columns])
        feature_df = engineer_features(feature_df)

        # Generate predictions
        probs = model.predict_proba(feature_df)[:, 1]
        preds = model.predict(feature_df)

        results_df = batch_df.copy()
        results_df["Churn_Probability_%"] = (probs * 100).round(1)
        results_df["Predicted_Churn"] = ["Yes" if p == 1 else "No" for p in preds]

        # Summary metrics
        m1, m2, m3 = st.columns(3)
        m1.metric("Total Customers", len(results_df))
        m2.metric("Predicted Churners", int((preds == 1).sum()))
        m3.metric("Predicted Churn Rate", f"{(preds.mean() * 100):.1f}%")

        st.dataframe(results_df.head(20), use_container_width=True)

        csv_out = results_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Full Predictions CSV",
            data=csv_out,
            file_name="churn_predictions.csv",
            mime="text/csv",
            type="primary",
        )

# ==========================================
# TAB 3: FEATURE IMPORTANCE
# ==========================================
with tab3:
    st.subheader("Top 15 Features Driving Churn Predictions")
    st.write("Based on LightGBM split importance from your trained pipeline:")

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    feature_names = preprocessor.get_feature_names_out()
    clean_names = [name.replace("num__", "").replace("cat__", "") for name in feature_names]

    importance_df = pd.DataFrame({
        "Feature": clean_names,
        "Importance": classifier.feature_importances_
    }).sort_values(by="Importance", ascending=False).head(15)

    st.bar_chart(importance_df.set_index("Feature"))
    st.dataframe(importance_df, use_container_width=True, hide_index=True)