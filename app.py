# app.py

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split

# ==============================
# 🌿 Page Config
# ==============================
st.set_page_config(page_title="LeafIris AI 🌿", layout="centered")

st.title("🌿 Leaf Iris Species Detection")
st.markdown("Predict Iris species using a Decision Tree ML model")

# ==============================
# 📊 Load Dataset
# ==============================
dataset = load_iris()

X = pd.DataFrame(dataset.data, columns=dataset.feature_names)
Y = dataset.target

# ==============================
# ✂️ Train Model
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, Y, test_size=0.25, random_state=0
)

model = DecisionTreeClassifier(
    criterion='entropy',
    max_depth=3,
    random_state=0
)

model.fit(X_train, y_train)

# ==============================
# 🎛️ Sidebar Inputs
# ==============================
st.sidebar.header("🌼 Enter Flower Details")

sepal_length = st.sidebar.slider("Sepal Length (cm)", 4.0, 8.0, 5.5)
sepal_width = st.sidebar.slider("Sepal Width (cm)", 2.0, 4.5, 3.0)
petal_length = st.sidebar.slider("Petal Length (cm)", 1.0, 7.0, 4.0)
petal_width = st.sidebar.slider("Petal Width (cm)", 0.1, 2.5, 1.0)

# ==============================
# 📥 Input Data
# ==============================
input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

# ==============================
# 🔮 Prediction
# ==============================
prediction = model.predict(input_data)
prediction_proba = model.predict_proba(input_data)

species = ["Setosa", "Versicolor", "Virginica"]

# ==============================
# 🎯 Output
# ==============================
st.subheader("🌟 Prediction Result")

st.success(f"Predicted Species: **{species[prediction[0]]}**")

st.subheader("📊 Prediction Confidence")

confidence_df = pd.DataFrame(
    prediction_proba,
    columns=species
)

st.bar_chart(confidence_df)

# ==============================
# 📌 Dataset Preview
# ==============================
if st.checkbox("Show Dataset"):
    st.write(X.head())

# ==============================
# ℹ️ About
# ==============================
st.markdown("---")
st.markdown("💡 Built using Decision Tree Classifier | Streamlit App")