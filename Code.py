import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    confusion_matrix, ConfusionMatrixDisplay,
    accuracy_score, precision_score, recall_score, f1_score
)
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Stock ML Dashboard", layout="wide")

# -------------------------------------------------
# LOAD DATA
# -------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("stock_data_preprocessed.csv")
    return df

df = load_data()

st.title("📈 Stock Market Machine Learning Dashboard")

# -------------------------------------------------
# SIDEBAR
# -------------------------------------------------
st.sidebar.header("Navigation")
option = st.sidebar.radio(
    "Select Section",
    ["EDA", "Price Prediction (Regression)", "Price Direction (Classification)"]
)

# -------------------------------------------------
# EDA SECTION
# -------------------------------------------------
if option == "EDA":
    st.subheader("📊 Exploratory Data Analysis")

    col1, col2 = st.columns(2)

    with col1:
        st.write("### Close Price Trend")
        fig, ax = plt.subplots()
        ax.plot(df['Close'])
        ax.set_xlabel("Time Index")
        ax.set_ylabel("Close Price")
        st.pyplot(fig)

    with col2:
        st.write("### Close Price Distribution")
        fig, ax = plt.subplots()
        sns.histplot(df['Close'], kde=True, ax=ax)
        st.pyplot(fig)

    st.write("### Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10,6))
    sns.heatmap(df.corr(), cmap="coolwarm", ax=ax)
    st.pyplot(fig)

# -------------------------------------------------
# REGRESSION SECTION
# -------------------------------------------------
elif option == "Price Prediction (Regression)":
    st.subheader("🔮 Stock Price Prediction (Regression)")

    X = df.select_dtypes(include=['int64','int32','float64']).drop(columns=['Close'])
    y = df['Close']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    st.write("### 📌 Model Performance")
    st.write(f"**MAE:** {mae:.2f}")
    st.write(f"**RMSE:** {rmse:.2f}")
    st.write(f"**R² Score:** {r2:.3f}")

    st.write("### Actual vs Predicted Prices")
    fig, ax = plt.subplots()
    ax.plot(y_test.values, label="Actual")
    ax.plot(y_pred, label="Predicted")
    ax.legend()
    st.pyplot(fig)

# -------------------------------------------------
# CLASSIFICATION SECTION
# -------------------------------------------------
else:
    st.subheader("📉 Price Direction Prediction (Classification)")

    # Create direction label
    df_cls = df.copy()
    df_cls['Direction'] = (df_cls['Close'].diff() > 0).astype(int)
    df_cls = df_cls.dropna()

    X = df_cls.select_dtypes(include=['int64','int32','float64']).drop(
        columns=['Close', 'Direction']
    )
    y = df_cls['Direction']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        random_state=42
    )
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    st.write("### 📌 Classification Metrics")
    st.write(f"**Accuracy:** {accuracy_score(y_test, y_pred):.3f}")
    st.write(f"**Precision:** {precision_score(y_test, y_pred):.3f}")
    st.write(f"**Recall:** {recall_score(y_test, y_pred):.3f}")
    st.write(f"**F1 Score:** {f1_score(y_test, y_pred):.3f}")

    st.write("### Confusion Matrix")
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots()
    disp = ConfusionMatrixDisplay(cm, display_labels=["Down", "Up"])
    disp.plot(ax=ax, cmap="Blues")
    st.pyplot(fig)
