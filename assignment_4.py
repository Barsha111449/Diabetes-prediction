import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, classification_report

# 🩺 App Title
st.title("🩺 Diabetes Prediction App using Logistic Regression")

# 📂 Load dataset from given path
@st.cache_data
def load_data():
    path = "C:/Users/Dell/OneDrive/Desktop/Assignment 2/assignment/diabetes_dataset.csv"
    return pd.read_csv(path)

# Load data and check for errors
try:
    df = load_data()
    st.success("✅ Dataset loaded successfully.")
except FileNotFoundError:
    st.error("❌ File not found at the specified path.")
    st.stop()
except Exception as e:
    st.error(f"❌ Error loading file: {e}")
    st.stop()

# 📊 Display dataset preview
st.subheader("📊 Dataset Preview")
st.dataframe(df.head())

# 🔧 Prepare features and target
if "Outcome" not in df.columns:
    st.error("❌ Column 'Outcome' not found in dataset.")
    st.stop()

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# 🧪 Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 🤖 Train logistic regression model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# 📈 Evaluate model
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

st.subheader("📈 Model Performance")
st.write(f"**Accuracy:** {accuracy:.2f}")
st.write(f"**Precision:** {precision:.2f}")
st.write(f"**Recall:** {recall:.2f}")

with st.expander("📋 Full Classification Report"):
    st.text(report)

# 🧍 Sidebar inputs for prediction
st.sidebar.header("🧑‍⚕️ Enter Patient Information")

def user_input():
    return pd.DataFrame({
        "Age": [st.sidebar.slider("Age", 18, 100, 30)],
        "Pregnancies": [st.sidebar.slider("Pregnancies", 0, 20, 2)],
        "BMI": [st.sidebar.slider("BMI", 10.0, 50.0, 25.0)],
        "Glucose": [st.sidebar.slider("Glucose", 50.0, 200.0, 100.0)],
        "BloodPressure": [st.sidebar.slider("Blood Pressure", 40.0, 130.0, 70.0)],
        "HbA1c": [st.sidebar.slider("HbA1c", 3.0, 10.0, 5.0)],
        "LDL": [st.sidebar.slider("LDL", 20.0, 200.0, 100.0)],
        "HDL": [st.sidebar.slider("HDL", 10.0, 100.0, 50.0)],
        "Triglycerides": [st.sidebar.slider("Triglycerides", 20.0, 300.0, 120.0)],
        "WaistCircumference": [st.sidebar.slider("Waist Circumference", 50.0, 150.0, 90.0)],
        "HipCircumference": [st.sidebar.slider("Hip Circumference", 50.0, 150.0, 100.0)],
        "WHR": [st.sidebar.slider("Waist-Hip Ratio", 0.6, 2.0, 0.9)],
        "FamilyHistory": [st.sidebar.selectbox("Family History", [0, 1])],
        "DietType": [st.sidebar.selectbox("Diet Type", [0, 1])],
        "Hypertension": [st.sidebar.selectbox("Hypertension", [0, 1])],
        "MedicationUse": [st.sidebar.selectbox("Medication Use", [0, 1])]
    })

# 📋 Show input and prediction
input_df = user_input()
st.subheader("📝 Entered Patient Data")
st.write(input_df)

# 🔮 Make prediction
prediction = model.predict(input_df)[0]
probability = model.predict_proba(input_df)[0][1]

st.subheader("🔮 Prediction Result")
st.write("**Diabetes Risk:**", "✅ Positive (1)" if prediction == 1 else "❌ Negative (0)")
st.write(f"**Probability of Diabetes:** {probability*100:.2f}%")
