
from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import pandas as pd
import uvicorn

app = FastAPI(title="Heart Disease Prediction API")

# Define request body - accept list of feature dicts
class Patient(BaseModel):
    data: dict

# Load default model
model = pickle.load(open("models/RandomForest.pkl","rb"))
scaler = pickle.load(open("models/scaler.pkl","rb"))

@app.get("/")
def read_root():
    return {"message":"Heart Disease Prediction API. POST to /predict with JSON body: {data: {feature1: val, ...}}"}

@app.post("/predict")
def predict(patient: Patient):
    df = pd.DataFrame([patient.data])
    try:
        preds = model.predict(df)
        probs = model.predict_proba(df)[:,1]
    except Exception:
        arr = scaler.transform(df)
        preds = model.predict(arr)
        probs = model.predict_proba(arr)[:,1]
    return {"prediction": int(preds[0]), "probability": float(probs[0])}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
