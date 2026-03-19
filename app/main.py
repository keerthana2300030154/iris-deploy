from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pickle
import numpy as np
import os

app = FastAPI(
    title="Iris Classifier API",
    description="Predict Iris flower species",
    version="1.0"
)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "iris_model.pkl")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

CLASS_NAMES = ["setosa", "versicolor", "virginica"]

class IrisInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

class Output(BaseModel):
    species: str
    species_id: int
    confidence: float

@app.get("/")
def home():
    return {"message": "API working"}

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict", response_model=Output)
def predict(data: IrisInput):
    try:
        features = np.array([[ 
            data.sepal_length,
            data.sepal_width,
            data.petal_length,
            data.petal_width
        ]])

        prediction = model.predict(features)[0]
        probs = model.predict_proba(features)[0]
        confidence = float(probs[prediction])

        return Output(
            species=CLASS_NAMES[prediction],
            species_id=int(prediction),
            confidence=round(confidence, 4)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))