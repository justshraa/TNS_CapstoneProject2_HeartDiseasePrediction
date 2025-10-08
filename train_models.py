import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
import joblib

# --- Paths ---
DATA_PATH = r"D:\Projects\TNS_CapstoneProject2\Data\heart_dataset.csv"
MODEL_DIR = r"D:\Projects\TNS_CapstoneProject2\models"
os.makedirs(MODEL_DIR, exist_ok=True)

# --- Load Dataset ---
data = pd.read_csv(DATA_PATH)

# --- Detect Target Column ---
target_col = None
for col in data.columns:
    if "target" in col.lower() or "disease" in col.lower():
        target_col = col
        break

if target_col is None:
    raise ValueError("❌ Target column not found!")

print(f"✅ Detected target column: '{target_col}'")

# --- Split Features & Target ---
X = data.drop(columns=[target_col])
y = data[target_col]

# --- Train-Test Split ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --- Scale Features ---
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --- Save Scaler ---
joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))

# --- Initialize Models ---
models = {
    "DecisionTree": DecisionTreeClassifier(random_state=42),
    "RandomForest": RandomForestClassifier(random_state=42),
    "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
    "SVC": SVC(probability=True, random_state=42),
}

# --- Train and Save Models ---
for name, model in models.items():
    print(f"🔹 Training {name}...")
    model.fit(X_train_scaled, y_train)
    joblib.dump(model, os.path.join(MODEL_DIR, f"{name}.pkl"))

print("\n✅ All models and scaler saved successfully in 'models/' folder.")
