
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from typing import Optional
import pandas as pd
import numpy as np
import joblib
import os

# =====================================================
# 1. API CONFIGURATION
# =====================================================

app = FastAPI(
    title="🌊 Tsunami Prediction API",
    description="""
    ## Earthquake-Based Tsunami Prediction

    Machine Learning API powered by XGBoost.

    Submit earthquake measurements to receive
    a model prediction and prediction probabilities.

    **Important:** This is an experimental ML API,
    not an official tsunami warning service.
    """,
    version="1.0.0",
    contact={
        "name": "Tsunami Prediction Project",
    },
    docs_url="/docs",
    redoc_url="/redoc"
)

# =====================================================
# 2. LOAD TRAINED MODEL
# =====================================================

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "model.pkl"
)

try:
    model = joblib.load(MODEL_PATH)
    print("XGBoost model loaded successfully!")

except Exception as e:
    model = None
    print(f"Model loading error: {e}")


# =====================================================
# 3. MODEL FEATURES
# =====================================================

FEATURES = [
    "magnitude",
    "cdi",
    "mmi",
    "sig",
    "nst",
    "dmin",
    "gap",
    "depth",
    "latitude",
    "longitude",
    "Year",
    "Month",
    "Season",
    "pacific_region",
    "is_major_quake",
    "is_great_quake",
    "Impact_Index",
    "network_coverage",
    "detection_quality",
    "log_nst"
]


# =====================================================
# 4. INPUT VALIDATION
# =====================================================

class EarthquakeInput(BaseModel):

    magnitude: float = Field(
        ge=0, le=10, description="Earthquake magnitude"
    )

    cdi: float = Field(
        ge=0, description="Community Decimal Intensity"
    )

    mmi: float = Field(
        ge=0, description="Modified Mercalli Intensity"
    )

    sig: float = Field(
        ge=0, description="Earthquake significance"
    )

    nst: int = Field(
        ge=0, description="Number of seismic stations"
    )

    dmin: float = Field(
        ge=0, description="Minimum distance"
    )

    gap: float = Field(
        ge=0, le=360, description="Azimuthal gap"
    )

    depth: float = Field(
        ge=0, description="Earthquake depth in km"
    )

    latitude: float = Field(
        ge=-90, le=90
    )

    longitude: float = Field(
        ge=-180, le=180
    )

    Year: int = Field(
        ge=1900, le=2100
    )

    Month: int = Field(
        ge=1, le=12
    )

    is_major_quake: bool = Field(
        description="Major earthquake flag from training definition"
    )

    is_great_quake: bool = Field(
        description="Great earthquake flag from training definition"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "magnitude": 7.2,
                "cdi": 4.0,
                "mmi": 6.0,
                "sig": 800,
                "nst": 45,
                "dmin": 0.8,
                "gap": 90,
                "depth": 20,
                "latitude": -10.5,
                "longitude": 150.2,
                "Year": 2026,
                "Month": 6,
                "is_major_quake": True,
                "is_great_quake": False
            }
        }


# =====================================================
# 5. FEATURE ENGINEERING
# =====================================================

def season_from_month(month):

    if month in [12, 1, 2]:
        return "Winter"

    elif month in [3, 4, 5]:
        return "Spring"

    elif month in [6, 7, 8]:
        return "Summer"

    else:
        return "Autumn"


# IMPORTANT:
# Replace this mapping if the training notebook
# used a different encoding.

SEASON_ENCODING = {
    "Autumn": 0,
    "Spring": 1,
    "Summer": 2,
    "Winter": 3
}


def create_features(data: EarthquakeInput):

    season = season_from_month(data.Month)

    # Provisional feature formulas.
    # They must match the training notebook exactly.

    pacific_region = int(
        data.longitude >= 120 or data.longitude <= -60
    )

    impact_index = (
        data.magnitude * data.mmi * data.sig
    ) / (data.depth + 1)

    network_coverage = (
        data.nst / (data.gap + 1)
    )

    detection_quality = (
        1 / (data.dmin + 0.01)
    )

    log_nst = np.log1p(data.nst)

    features = {
        "magnitude": data.magnitude,
        "cdi": data.cdi,
        "mmi": data.mmi,
        "sig": data.sig,
        "nst": data.nst,
        "dmin": data.dmin,
        "gap": data.gap,
        "depth": data.depth,
        "latitude": data.latitude,
        "longitude": data.longitude,
        "Year": data.Year,
        "Month": data.Month,
        "Season": SEASON_ENCODING[season],
        "pacific_region": pacific_region,
        "is_major_quake": int(data.is_major_quake),
        "is_great_quake": int(data.is_great_quake),
        "Impact_Index": impact_index,
        "network_coverage": network_coverage,
        "detection_quality": detection_quality,
        "log_nst": log_nst
    }

    # Preserve exact training feature order
    input_df = pd.DataFrame(
        [features],
        columns=FEATURES
    )

    return input_df, season


# =====================================================
# 6. HOME PAGE
# =====================================================

@app.get("/", response_class=HTMLResponse, tags=["General"])
def home():

    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Tsunami Prediction API</title>
        <style>
            body {
                font-family: Arial, sans-serif;
                background: linear-gradient(135deg,#063B5C,#087EAA);
                color: white;
                text-align: center;
                padding: 80px 20px;
            }
            .container {
                max-width: 700px;
                margin: auto;
                background: rgba(255,255,255,0.12);
                padding: 40px;
                border-radius: 20px;
            }
            h1 { font-size: 38px; }
            p { font-size: 18px; line-height: 1.7; }
            a {
                display: inline-block;
                background: white;
                color: #075985;
                padding: 14px 25px;
                margin: 12px;
                border-radius: 9px;
                text-decoration: none;
                font-weight: bold;
            }
            a:hover { background: #DCEFF8; }
            .note { font-size: 13px; opacity: .8; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🌊 Tsunami Prediction API</h1>
            <p>
                Earthquake Analysis & Machine Learning
            </p>
            <p>
                An XGBoost-powered API for predicting
                tsunami-related outcomes from earthquake data.
            </p>
            <a href="/docs">Open Swagger UI</a>
            <a href="/redoc">Open ReDoc</a>
            <p class="note">
                Experimental prediction tool. Not an official warning system.
            </p>
        </div>
    </body>
    </html>
    """


# =====================================================
# 7. HEALTH CHECK
# =====================================================

@app.get("/health", tags=["General"])
def health_check():

    return {
        "status": "healthy" if model is not None else "model_not_loaded",
        "model": "XGBoost",
        "model_loaded": model is not None
    }


# =====================================================
# 8. PREDICTION ENDPOINT
# =====================================================

@app.post("/predict", tags=["Prediction"])
def predict_tsunami(data: EarthquakeInput):

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded. Check model.pkl."
        )

    try:

        input_df, season = create_features(data)

        # Verify model feature names if available
        if hasattr(model, "feature_names_in_"):

            expected = list(model.feature_names_in_)

            if set(expected) != set(FEATURES):
                raise HTTPException(
                    status_code=500,
                    detail="Model feature names do not match API features."
                )

            input_df = input_df[expected]

        # Model prediction
        prediction = model.predict(input_df)[0]

        result = {
            0: "No Tsunami",
            1: "Tsunami"
        }.get(int(prediction), str(prediction))

        response = {
            "prediction": int(prediction),
            "result": result,
            "model": "XGBoost",
            "earthquake": {
                "magnitude": data.magnitude,
                "depth_km": data.depth,
                "latitude": data.latitude,
                "longitude": data.longitude,
                "year": data.Year,
                "month": data.Month,
                "season": season
            }
        }

        # Prediction probabilities
        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(
                input_df
            )[0]

            response["probabilities"] = {
                str(class_label): round(
                    float(probability) * 100, 2
                )
                for class_label, probability
                in zip(model.classes_, probabilities)
            }

        return response

    except HTTPException:
        raise

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


# =====================================================
# 9. FEATURE INFORMATION ENDPOINT
# =====================================================

@app.get("/features", tags=["General"])
def get_features():

    return {
        "total_features": len(FEATURES),
        "features": FEATURES
    }
