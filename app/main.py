
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

# Locate the project root and saved model
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "house_price_model.joblib"

# Load the model once when the application starts
model = joblib.load(MODEL_PATH)

# Create the FastAPI application
app = FastAPI(
    title="House Price Prediction API",
    description="Predict house prices using a trained machine learning model.",
    version="1.0.0",
)

SUPPORTED_LOCATIONS = {
    "Butwal",
    "Pokhara",
    "Kathmandu",
    
}

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

# Define and validate the incoming request
class HouseInput(BaseModel):
    Area: float = Field(gt=0, description="House area")
    Bedrooms: int = Field(ge=1, le=20)
    Bathrooms: int = Field(ge=1, le=20)
    Age: int = Field(ge=0, le=200)
    Location: str = Field(min_length=1)


@app.get("/")
def home():
    return {"message": "House Price Prediction API is running"}


@app.post("/predict")
def predict_house_price(house: HouseInput):

    if house.Location not in SUPPORTED_LOCATIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported location: {house.Location}. "
                "Supported locations are Butwal, Pokhara, Kathmandu."
            ),
        )

    house_data = pd.DataFrame([house.model_dump()])
    prediction = model.predict(house_data)[0]

    return {
        "predicted_price": round(float(prediction), 2),
        "currency": "NPR",
    }

