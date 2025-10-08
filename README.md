# 💓 Heart Disease Prediction System

**Capstone Project 2 – TNS AIML Training**  
**Group 5 (7 Members)**

### **Group Members:**

- **Leader:** Bhoomi Sanjay Jadhav
- Apoorva Pravin Kadam
- Sanskruti Sanjay Kadam
- Rajesh Mahadev Belgaonkar
- Sahil Satish Pawar
- Lucky Rajnath Prajapati
- Shrawani Chandrashekhar Gaonkar

---

## 📌 Project Overview

Heart disease is one of the leading causes of death worldwide. Early detection is crucial to prevent severe complications.

This project implements a **machine learning-based Heart Disease Detection System** with the following features:

- Predict heart disease from patient medical data.
- Two input modes: **CSV file upload** and **manual entry**.
- Multiple models supported: **Decision Tree, Random Forest, Logistic Regression, SVM**.
- Visual feedback for predictions (bar chart for CSV uploads, manual input visual as-is).
- User-friendly **Streamlit interface**.

---

## 🛠️ Technologies Used

- **Python 3.10+**
- **Streamlit** – Web application interface
- **Scikit-learn** – Machine learning models and preprocessing
- **Pandas & NumPy** – Data processing
- **Plotly** – Visualization
- **Joblib / Pickle** – Saving and loading models and scaler

---

## 📂 Project Structure

```
TNS_CapstoneProject2/
│
├── Data/
│   └── heart_dataset.csv           # Raw dataset used for training
│
├── models/
│   ├── DecisionTree.pkl            # Trained Decision Tree model
│   ├── RandomForest.pkl            # Trained Random Forest model
│   ├── LogisticRegression.pkl      # Trained Logistic Regression model
│   ├── SVC.pkl                     # Trained SVM model
│   └── scaler.pkl                  # StandardScaler used for feature scaling
│
├── frontend/
│   └── app.py                      # Streamlit app for predictions
│
├── train_models.py                 # Script to train models and save .pkl files
└── README.md
```

---

## 🚀 Features

### 1️⃣ CSV File Prediction

- Upload a CSV with patient features.
- Automatically predicts heart disease for each patient.
- **Simple bar chart** shows counts of `Yes` / `No` predictions.
- Download predictions as a CSV.

### 2️⃣ Manual Entry Prediction

- Enter patient medical details using a form.
- Instant prediction: **High risk** or **No Heart Disease**.
- Optional confidence score displayed.

### 3️⃣ Supported Models

- Decision Tree
- Random Forest
- Logistic Regression
- SVM

---

## ⚡ How to Run the Project

### 1️⃣ Clone the repository

```bash
git clone <repository_url>
cd TNS_CapstoneProject2
```

### 2️⃣ Create a virtual environment

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate    # Linux / Mac
```

### 3️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

**`requirements.txt` should include:**

```
streamlit
pandas
numpy
scikit-learn
plotly
joblib
```

### 4️⃣ Run the Streamlit app

```bash
streamlit run frontend/app.py
```

### 5️⃣ Use the App

- Choose input mode: **CSV** or **Manual entry**
- Select a model
- Get predictions and visualizations

---
