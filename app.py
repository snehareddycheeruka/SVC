# ---------------------------------------------------
# IMPORT LIBRARIES
# ---------------------------------------------------

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------

st.set_page_config(
    page_title="Breast Cancer Predictor",
    page_icon="🩺",
    layout="wide"
)

# ---------------------------------------------------
# CUSTOM CSS
# ---------------------------------------------------

st.markdown("""
<style>

.main {
    background-color: #f5f7fb;
}

.title {
    text-align: center;
    font-size: 48px;
    font-weight: bold;
    color: #c1121f;
}

.subtitle {
    text-align: center;
    color: gray;
    font-size: 18px;
}

.stButton>button {
    width: 100%;
    height: 50px;
    border-radius: 10px;
    background-color: #c1121f;
    color: white;
    font-size: 18px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------
# TITLE
# ---------------------------------------------------

st.markdown(
    '<p class="title">🩺 Breast Cancer Prediction System</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">AI Diagnosis using Random Forest Machine Learning</p>',
    unsafe_allow_html=True
)

st.markdown("---")

# ---------------------------------------------------
# LOAD DATASET
# ---------------------------------------------------

@st.cache_data
def load_data():

    cancer = load_breast_cancer()

    X = pd.DataFrame(
        cancer.data,
        columns=cancer.feature_names
    )

    y = pd.Series(cancer.target)

    return cancer, X, y

cancer, X, y = load_data()

# ---------------------------------------------------
# TRAIN MODEL
# ---------------------------------------------------

@st.cache_resource
def train_model():

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    return (
        model,
        X_train,
        X_test,
        y_train,
        y_test,
        y_pred,
        accuracy
    )

(
    model,
    X_train,
    X_test,
    y_train,
    y_test,
    y_pred,
    accuracy
) = train_model()

# ---------------------------------------------------
# SIDEBAR
# ---------------------------------------------------

st.sidebar.title("📌 Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Prediction",
        "Visualizations",
        "Model Performance",
        "Dataset"
    ]
)

# ===================================================
# PREDICTION PAGE (FIRST PAGE)
# ===================================================

if page == "Prediction":

    st.header("🔍 Predict Breast Cancer")

    st.write("Enter patient details below:")

    input_data = []

    col1, col2 = st.columns(2)

    # ONLY FIRST 10 FEATURES
    features = cancer.feature_names[:10]

    for i, feature in enumerate(features):

        mean_value = float(X[feature].mean())

        if i % 2 == 0:

            with col1:

                value = st.number_input(
                    feature,
                    value=mean_value,
                    format="%.4f",
                    key=feature
                )

        else:

            with col2:

                value = st.number_input(
                    feature,
                    value=mean_value,
                    format="%.4f",
                    key=feature
                )

        input_data.append(value)

    # Remaining features auto-filled

    remaining_features = cancer.feature_names[10:]

    for feature in remaining_features:

        input_data.append(float(X[feature].mean()))

    # PREDICT BUTTON

    if st.button("Predict Cancer Type"):

        input_array = np.array(input_data).reshape(1, -1)

        prediction = model.predict(input_array)

        probability = model.predict_proba(input_array)

        st.markdown("---")

        st.subheader("Prediction Result")

        if prediction[0] == 0:

            st.error("⚠️ Malignant Cancer Detected")

        else:

            st.success("✅ Benign Cancer Detected")

        # Probability

        st.write("### Prediction Probability")

        prob_df = pd.DataFrame({
            "Class": ["Malignant", "Benign"],
            "Probability": probability[0]
        })

        st.dataframe(prob_df)

# ===================================================
# VISUALIZATION PAGE
# ===================================================

elif page == "Visualizations":

    st.header("📊 Breast Cancer Visualizations")

    tab1, tab2, tab3 = st.tabs([
        "Distribution",
        "Heatmap",
        "Feature Importance"
    ])

    # ---------------------------------------------------
    # TAB 1
    # ---------------------------------------------------

    with tab1:

        st.subheader("Feature Distribution")

        selected_feature = st.selectbox(
            "Select Feature",
            X.columns
        )

        fig1, ax1 = plt.subplots(figsize=(12, 5))

        sns.histplot(
            X[selected_feature],
            kde=True,
            ax=ax1
        )

        plt.title(selected_feature)

        st.pyplot(fig1)

    # ---------------------------------------------------
    # TAB 2
    # ---------------------------------------------------

    with tab2:

        st.subheader("Correlation Heatmap")

        fig2, ax2 = plt.subplots(figsize=(12, 8))

        correlation = X.corr()

        sns.heatmap(
            correlation,
            cmap="coolwarm",
            ax=ax2
        )

        st.pyplot(fig2)

    # ---------------------------------------------------
    # TAB 3
    # ---------------------------------------------------

    with tab3:

        st.subheader("Top 10 Important Features")

        importance_df = pd.DataFrame({
            "Feature": X.columns,
            "Importance": model.feature_importances_
        })

        importance_df = importance_df.sort_values(
            by="Importance",
            ascending=False
        ).head(10)

        fig3, ax3 = plt.subplots(figsize=(10, 6))

        sns.barplot(
            x="Importance",
            y="Feature",
            data=importance_df,
            ax=ax3
        )

        st.pyplot(fig3)

# ===================================================
# MODEL PERFORMANCE PAGE
# ===================================================

elif page == "Model Performance":

    st.header("📈 Model Performance")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Accuracy", f"{accuracy:.2f}")

    with col2:
        st.metric("Training Samples", len(X_train))

    with col3:
        st.metric("Testing Samples", len(X_test))

    # Confusion Matrix

    st.subheader("Confusion Matrix")

    cm = confusion_matrix(y_test, y_pred)

    fig4, ax4 = plt.subplots(figsize=(6, 4))

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Reds',
        xticklabels=cancer.target_names,
        yticklabels=cancer.target_names,
        ax=ax4
    )

    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    st.pyplot(fig4)

    # Classification Report

    st.subheader("Classification Report")

    report = classification_report(
        y_test,
        y_pred,
        target_names=cancer.target_names,
        output_dict=True
    )

    report_df = pd.DataFrame(report).transpose()

    st.dataframe(report_df)

# ===================================================
# DATASET PAGE
# ===================================================

elif page == "Dataset":

    st.header("📂 Dataset Overview")

    st.subheader("Dataset Preview")

    st.dataframe(X.head())

    st.subheader("Dataset Statistics")

    st.dataframe(X.describe())

# ---------------------------------------------------
# FOOTER
# ---------------------------------------------------

st.markdown("---")

st.markdown(
    """
    <center>
        <h4>
            Developed using Streamlit & Random Forest
        </h4>
    </center>
    """,
    unsafe_allow_html=True
)