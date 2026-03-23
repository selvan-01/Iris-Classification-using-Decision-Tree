
"""
🌿 Leaf Iris Species Detection using Decision Tree

This project classifies Iris flower species using a Decision Tree model.
It includes:
- Data loading
- Train-test split
- Hyperparameter tuning (max_depth)
- Model training & evaluation
"""

# ==============================
# 📦 Import Required Libraries
# ==============================
from sklearn.datasets import load_iris
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score


# ==============================
# 📊 Load Dataset
# ==============================
dataset = load_iris()

# Features (Sepal & Petal measurements)
X = pd.DataFrame(dataset.data, columns=dataset.feature_names)

# Target (Species: Setosa, Versicolor, Virginica)
Y = dataset.target


# ==============================
# 🔍 Dataset Overview
# ==============================
print("Feature Data:\n", X.head())
print("\nTarget Labels:\n", Y[:10])
print("\nDataset Shape:", X.shape)


# ==============================
# ✂️ Split Dataset (Train & Test)
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, Y, test_size=0.25, random_state=0
)

print("\nTraining Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)


# ==============================
# 📈 Hyperparameter Tuning
# Finding Best max_depth
# ==============================
accuracy = []

for i in range(1, 10):
    model = DecisionTreeClassifier(max_depth=i, random_state=0)
    model.fit(X_train, y_train)
    
    pred = model.predict(X_test)
    score = accuracy_score(y_test, pred)
    
    accuracy.append(score)

# Plot Accuracy vs Max Depth
plt.figure(figsize=(10, 5))
plt.plot(range(1, 10), accuracy, marker='o')
plt.title('Finding Best max_depth')
plt.xlabel('Max Depth')
plt.ylabel('Accuracy')
plt.grid()
plt.show()


# ==============================
# 🤖 Model Training
# ==============================
model = DecisionTreeClassifier(
    criterion='entropy',  # Information Gain
    max_depth=3,
    random_state=0
)

model.fit(X_train, y_train)


# ==============================
# 🔮 Prediction
# ==============================
y_pred = model.predict(X_test)

# Compare Predicted vs Actual
print("\nPredicted vs Actual:\n")
print(np.concatenate(
    (y_pred.reshape(len(y_pred), 1), y_test.reshape(len(y_test), 1)), axis=1
))


# ==============================
# 🎯 Model Evaluation
# ==============================
accuracy = accuracy_score(y_test, y_pred)
print("\n✅ Accuracy of the Model: {:.2f}%".format(accuracy * 100))