import streamlit as st
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

# ------------------------------------
# PAGE CONFIG
# ------------------------------------

st.set_page_config(
    page_title="Diabetes Risk Prediction",
    layout="wide"
)

st.title("🩺 Diabetes Risk Prediction & Health Analytics")

# ------------------------------------
# SIDEBAR
# ------------------------------------

page = st.sidebar.radio(
    "Navigation",
    [
        "Dataset Overview",
        "EDA",
        "Regression",
        "Classification"
    ]
)

# ------------------------------------
# FILE UPLOAD
# ------------------------------------

uploaded_file = st.file_uploader(
    "Upload CSV Dataset",
    type=["csv"]
)

if uploaded_file is None:
    st.info("Please upload your dataset")
    st.stop()

# ------------------------------------
# LOAD DATA
# ------------------------------------

df = pd.read_csv(uploaded_file)

original_df = df.copy()

# ------------------------------------
# PREPROCESSING
# ------------------------------------

numeric_cols = df.select_dtypes(
    include=np.number
).columns

categorical_cols = df.select_dtypes(
    exclude=np.number
).columns

# Missing values

for col in numeric_cols:
    df[col] = df[col].fillna(
        df[col].median()
    )

for col in categorical_cols:
    if len(df[col].mode()) > 0:
        df[col] = df[col].fillna(
            df[col].mode()[0]
        )

# Encoding

encoders = {}

for col in categorical_cols:

    le = LabelEncoder()

    df[col] = le.fit_transform(
        df[col].astype(str)
    )

    encoders[col] = le

# ------------------------------------
# DATASET OVERVIEW
# ------------------------------------

if page == "Dataset Overview":

    st.subheader("Dataset Preview")

    st.dataframe(df.head())

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Rows",
        df.shape[0]
    )

    c2.metric(
        "Columns",
        df.shape[1]
    )

    c3.metric(
        "Missing Values",
        int(df.isnull().sum().sum())
    )

    c4.metric(
        "Features",
        len(df.columns)
    )

    st.subheader("Dataset Information")

    info_df = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str)
    })

    st.dataframe(info_df)

    st.subheader("Statistical Summary")

    st.dataframe(
        df.describe()
    )

    st.subheader("Processed Dataset")

    st.dataframe(df)

    csv = df.to_csv(index=False)

    st.download_button(
        "📥 Download Processed Dataset",
        csv,
        "processed_dataset.csv",
        "text/csv"
    )

# ------------------------------------
# EDA
# ------------------------------------

elif page == "EDA":

    st.subheader("Correlation Heatmap")

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    sns.heatmap(
        df.corr(numeric_only=True),
        annot=True,
        cmap="coolwarm",
        ax=ax
    )

    st.pyplot(fig)

    st.divider()

    st.subheader("Histogram")

    feature = st.selectbox(
        "Select Numeric Feature",
        numeric_cols
    )

    fig, ax = plt.subplots()

    df[feature].hist(
        bins=20,
        ax=ax
    )

    ax.set_title(
        f"Distribution of {feature}"
    )

    st.pyplot(fig)

    st.divider()

    st.subheader("Scatter Plot")

    x_axis = st.selectbox(
        "Select X Axis",
        numeric_cols,
        key="x"
    )

    y_axis = st.selectbox(
        "Select Y Axis",
        numeric_cols,
        key="y"
    )

    fig, ax = plt.subplots()

    ax.scatter(
        df[x_axis],
        df[y_axis]
    )

    ax.set_xlabel(x_axis)
    ax.set_ylabel(y_axis)

    st.pyplot(fig)

    if "diabetes_risk" in df.columns:

        st.divider()

        st.subheader(
            "Diabetes Risk Distribution"
        )

        fig, ax = plt.subplots()

        df["diabetes_risk"].value_counts().plot(
            kind="bar",
            ax=ax
        )

        st.pyplot(fig)

# ------------------------------------
# REGRESSION
# ------------------------------------

elif page == "Regression":

    if "glucose_90day_avg" not in df.columns:

        st.error(
            "Column 'glucose_90day_avg' not found"
        )

    else:

        features = [
            c for c in df.columns
            if c not in [
                "glucose_90day_avg",
                "diabetes_risk"
            ]
        ]

        X = df[features]
        y = df["glucose_90day_avg"]

        scaler = StandardScaler()

        X = scaler.fit_transform(X)

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42
        )

        model = LinearRegression()

        model.fit(
            X_train,
            y_train
        )

        pred = model.predict(
            X_test
        )

        st.subheader(
            "Regression Performance"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "R² Score",
            round(
                r2_score(
                    y_test,
                    pred
                ),
                4
            )
        )

        c2.metric(
            "MAE",
            round(
                mean_absolute_error(
                    y_test,
                    pred
                ),
                4
            )
        )

        c3.metric(
            "RMSE",
            round(
                np.sqrt(
                    mean_squared_error(
                        y_test,
                        pred
                    )
                ),
                4
            )
        )

        st.subheader(
            "Actual vs Predicted"
        )

        result_df = pd.DataFrame({
            "Actual": y_test.values,
            "Predicted": pred
        })

        st.dataframe(
            result_df.head(20)
        )

# ------------------------------------
# CLASSIFICATION
# ------------------------------------

elif page == "Classification":

    if "diabetes_risk" not in df.columns:

        st.error(
            "Column 'diabetes_risk' not found"
        )

    else:

        features = [
            c for c in df.columns
            if c not in [
                "diabetes_risk",
                "glucose_90day_avg"
            ]
        ]

        X = df[features]
        y = df["diabetes_risk"]

        scaler = StandardScaler()

        X = scaler.fit_transform(X)

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42
        )

        clf = LogisticRegression(
            max_iter=1000
        )

        clf.fit(
            X_train,
            y_train
        )

        pred = clf.predict(
            X_test
        )

        accuracy = accuracy_score(
            y_test,
            pred
        )

        st.metric(
            "Accuracy",
            round(
                accuracy,
                4
            )
        )

        st.subheader(
            "Confusion Matrix"
        )

        cm = confusion_matrix(
            y_test,
            pred
        )

        fig, ax = plt.subplots()

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            ax=ax
        )

        st.pyplot(fig)

        st.subheader(
            "Classification Report"
        )

        st.text(
            classification_report(
                y_test,
                pred
            )
        )

        st.subheader(
            "Feature Importance"
        )

        importance = pd.DataFrame({

            "Feature": features,

            "Importance":
            np.abs(
                clf.coef_[0]
            )

        })

        importance = importance.sort_values(
            by="Importance",
            ascending=False
        )

        st.dataframe(
            importance
        )

        fig, ax = plt.subplots(
            figsize=(8, 6)
        )

        ax.barh(
            importance["Feature"],
            importance["Importance"]
        )

        ax.set_title(
            "Feature Importance"
        )

        st.pyplot(fig)