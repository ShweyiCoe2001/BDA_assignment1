import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Try reading the dataset with different options
try:
    # Attempt to load with the default delimiter (comma)
    wine = pd.read_csv('winequality-red.csv')
except pd.errors.ParserError:
    # Try loading with a semicolon delimiter if there is a parsing error
    wine = pd.read_csv('winequality-red.csv', sep=';')

# Display the dataset information and first few rows
st.title('Wine Quality Prediction')
st.write('This is a machine learning model to predict the quality of wine.')
st.write('Dataset used: Wine Quality Dataset')

st.write(wine.head())  # Show first 5 rows of the dataset

# Feature importance plot (Random Forest Model)
X = wine.drop('quality', axis=1)
y = wine['quality']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Accuracy Score
accuracy = accuracy_score(y_test, y_pred)
st.write(f'Accuracy: {accuracy:.2f}')
st.write('Classification Report:')
st.text(classification_report(y_test, y_pred))

# Show feature importance plot
importances = model.feature_importances_
feature_names = X.columns
sorted_idx = np.argsort(importances)[::-1]

fig, ax = plt.subplots()
sns.barplot(x=importances[sorted_idx], y=feature_names[sorted_idx], ax=ax)
ax.set_title('Feature Importance (Random Forest)')
st.pyplot(fig)

# Model Predictions using Streamlit sliders (User input)
st.sidebar.header('User Input')

def user_input():
    fixed_acidity = st.sidebar.slider('Fixed Acidity', float(X.fixed_acidity.min()), float(X.fixed_acidity.max()), float(X.fixed_acidity.mean()))
    volatile_acidity = st.sidebar.slider('Volatile Acidity', float(X.volatile_acidity.min()), float(X.volatile_acidity.max()), float(X.volatile_acidity.mean()))
    citric_acid = st.sidebar.slider('Citric Acid', float(X.citric_acid.min()), float(X.citric_acid.max()), float(X.citric_acid.mean()))
    residual_sugar = st.sidebar.slider('Residual Sugar', float(X.residual_sugar.min()), float(X.residual_sugar.max()), float(X.residual_sugar.mean()))
    chlorides = st.sidebar.slider('Chlorides', float(X.chlorides.min()), float(X.chlorides.max()), float(X.chlorides.mean()))
    free_sulfur_dioxide = st.sidebar.slider('Free Sulfur Dioxide', float(X.free_sulfur_dioxide.min()), float(X.free_sulfur_dioxide.max()), float(X.free_sulfur_dioxide.mean()))
    total_sulfur_dioxide = st.sidebar.slider('Total Sulfur Dioxide', float(X.total_sulfur_dioxide.min()), float(X.total_sulfur_dioxide.max()), float(X.total_sulfur_dioxide.mean()))
    density = st.sidebar.slider('Density', float(X.density.min()), float(X.density.max()), float(X.density.mean()))
    pH = st.sidebar.slider('pH', float(X.pH.min()), float(X.pH.max()), float(X.pH.mean()))
    sulphates = st.sidebar.slider('Sulphates', float(X.sulphates.min()), float(X.sulphates.max()), float(X.sulphates.mean()))
    alcohol = st.sidebar.slider('Alcohol', float(X.alcohol.min()), float(X.alcohol.max()), float(X.alcohol.mean()))

    user_data = {
        'fixed_acidity': fixed_acidity,
        'volatile_acidity': volatile_acidity,
        'citric_acid': citric_acid,
        'residual_sugar': residual_sugar,
        'chlorides': chlorides,
        'free_sulfur_dioxide': free_sulfur_dioxide,
        'total_sulfur_dioxide': total_sulfur_dioxide,
        'density': density,
        'pH': pH,
        'sulphates': sulphates,
        'alcohol': alcohol
    }
    
    return pd.DataFrame(user_data, index=[0])

input_df = user_input()
st.write(input_df)

# Predict the wine quality
prediction = model.predict(input_df)
st.write(f'Predicted Quality: {prediction[0]}')
