from pathlib import Path
from io import StringIO

import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# Page setup
st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="🤖",
    layout="centered"
)

st.title("HelpDesk AI")

st.write(
    "HelpDesk AI is a beginner AI application that reads "
    "support requests and predicts whether they belong to "
    "Technology, Billing, or Account Access."
)

st.divider()


# Load the existing CSV file
csv_path = Path(__file__).parent / "tickets.csv"

if not csv_path.exists():
    st.error("The tickets.csv file is missing. Please put it in the same folder as app.py.")
    st.stop()


# Read CSV contents
try:
    csv_contents = csv_path.read_text(encoding="utf-8")
    df = pd.read_csv(StringIO(csv_contents))
except Exception:
    st.error("There was a problem reading tickets.csv. Please check the file.")
    st.stop()


# Check required columns
required_columns = ["request", "category"]

if not all(column in df.columns for column in required_columns):
    st.error("Your CSV must contain the columns: request and category.")
    st.stop()


# Check for missing or blank values
if df[required_columns].isnull().any().any():
    st.error("Your dataset contains missing values. Please fix the CSV.")
    st.stop()

for column in required_columns:
    if df[column].astype(str).str.strip().eq("").any():
        st.error("Your dataset contains blank values. Please fix the CSV.")
        st.stop()


# Check dataset size and category counts
expected_counts = {
    "Technology": 30,
    "Billing": 30,
    "Account Access": 30
}

actual_counts = df["category"].value_counts().to_dict()

if len(df) != 90 or actual_counts != expected_counts:
    st.error(
        "Your dataset is invalid. It must contain exactly "
        "90 requests: 30 Technology, 30 Billing, and "
        "30 Account Access."
    )
    st.stop()


# Train and evaluate the AI model
@st.cache_data
def train_model(csv_data):

    data = pd.read_csv(StringIO(csv_data))

    X = data["request"]
    y = data["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression(random_state=42))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    return model, accuracy, len(X_test), data["category"].value_counts().to_dict()


model, accuracy, test_examples, counts = train_model(csv_contents)


# Dataset information
st.header("Dataset Information")

st.write("Your AI model uses 90 fictional support requests.")

st.write("Category counts:")

st.write(f"💻 Technology: {counts['Technology']}")
st.write(f"💳 Billing: {counts['Billing']}")
st.write(f"🔐 Account Access: {counts['Account Access']}")

st.divider()


# Model performance
st.header("Model Performance")

st.metric("Test Accuracy", f"{accuracy:.1%}")

st.metric("Number of Test Examples", test_examples)

st.info(
    "Accuracy measures performance on fictional test data. "
    "It does not measure confidence in an individual prediction."
)

st.divider()


# Request classification
st.header("Classify a Support Request")

st.write("Type a support request below to see what the AI predicts.")

user_request = st.text_area(
    "Enter your support request:",
    height=150,
    placeholder="Example: My computer keeps freezing."
)

if st.button("Classify Request", use_container_width=True):

    if not user_request.strip():
        st.warning("Please enter a support request first.")

    else:
        prediction = model.predict([user_request.strip()])[0]

        st.subheader("Predicted Category")

        st.success(prediction)


# Example requests
st.divider()

st.header("Example Requests")

st.write("Try these example requests:")

st.write("💻 Technology: My laptop keeps freezing when I open programs.")

st.write("💳 Billing: I was charged twice for my subscription.")

st.write("🔐 Account Access: I forgot my password and cannot sign in.")


# How it works
st.divider()

st.header("How It Works")

st.write(
    "1. The app loads 90 fictional support requests from tickets.csv."
)

st.write(
    "2. The data is split into training and testing groups."
)

st.write(
    "3. TF-IDF changes text into numbers the AI can understand."
)

st.write(
    "4. Logistic Regression learns patterns from the training data."
)

st.write(
    "5. The model predicts a category for each new support request."
)

st.divider()

# Classroom warning
st.warning(
    "Classroom prototype trained on fictional examples. "
    "Predictions may be incorrect. Unrelated requests may still receive a category."
)