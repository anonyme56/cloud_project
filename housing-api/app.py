"""
app.py
API FastAPI exposant le modèle de prédiction de prix de logement
(dataset California Housing).
"""

from contextlib import asynccontextmanager
from typing import List

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = "model.joblib"


class HousingFeatures(BaseModel):
    MedInc: float = Field(..., description="Revenu médian")
    HouseAge: float = Field(..., description="Âge moyen des logements")
    AveRooms: float = Field(..., description="Nombre moyen de pièces")
    AveBedrms: float = Field(..., description="Nombre moyen de chambres")
    Population: float = Field(..., description="Population du quartier")
    AveOccup: float = Field(..., description="Occupation moyenne")
    Latitude: float = Field(..., description="Latitude")
    Longitude: float = Field(..., description="Longitude")

    class Config:
        json_schema_extra = {
            "example": {
                "MedInc": 8.3,
                "HouseAge": 41,
                "AveRooms": 6.9,
                "AveBedrms": 1.0,
                "Population": 322,
                "AveOccup": 2.5,
                "Latitude": 37.88,
                "Longitude": -122.23,
            }
        }


class PredictionOutput(BaseModel):
    predicted_house_value: float


# Variable globale contenant le modèle chargé
model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Chargement du modèle au démarrage de l'API (une seule fois)
    global model
    try:
        model = joblib.load(MODEL_PATH)
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"Le fichier {MODEL_PATH} est introuvable. "
            "Exécutez d'abord `python train.py`."
        ) from exc
    yield
    # (optionnel) nettoyage au shutdown


app = FastAPI(
    title="Housing Price Prediction API",
    description="API de prédiction de la valeur médiane d'un logement (California Housing)",
    version="1.0.0",
    lifespan=lifespan,
)


def _features_to_list(features: HousingFeatures):
    return [
        [
            features.MedInc,
            features.HouseAge,
            features.AveRooms,
            features.AveBedrms,
            features.Population,
            features.AveOccup,
            features.Latitude,
            features.Longitude,
        ]
    ]


@app.get("/health")
def health():
    """Vérifie que l'API fonctionne et que le modèle est chargé."""
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict", response_model=PredictionOutput)
def predict(features: HousingFeatures):
    """Prédit la valeur médiane d'un logement à partir de ses caractéristiques."""
    if model is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé")

    X = _features_to_list(features)
    prediction = model.predict(X)[0]
    return PredictionOutput(predicted_house_value=round(float(prediction), 2))


@app.post("/predict_batch", response_model=List[PredictionOutput])
def predict_batch(features_list: List[HousingFeatures]):
    """Prédit la valeur médiane pour plusieurs logements en une seule requête (bonus)."""
    if model is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé")

    X = [
        [
            f.MedInc,
            f.HouseAge,
            f.AveRooms,
            f.AveBedrms,
            f.Population,
            f.AveOccup,
            f.Latitude,
            f.Longitude,
        ]
        for f in features_list
    ]
    predictions = model.predict(X)
    return [
        PredictionOutput(predicted_house_value=round(float(p), 2))
        for p in predictions
    ]
