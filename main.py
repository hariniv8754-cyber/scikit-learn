
import joblib
import pandas as pd
import os
import sklearn

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from schemas import BanknoteInput


MODEL_PATH = "models/model.joblib"


@asynccontextmanager
async def lifespan(app: FastAPI):

    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(
            "Model not found. Run train_model.py first."
        )

    bundle = joblib.load(MODEL_PATH)

    if bundle["sklearn_version"] != sklearn.__version__:
        raise RuntimeError(
            "Scikit-learn version mismatch. "
            "Use the version used during training."
        )

    app.state.model = bundle["pipeline"]
    app.state.features = bundle["features"]
    app.state.model_version = bundle["model_version"]

    print("ML Model Loaded Successfully")

    yield

    print("FastAPI Application Stopped")


app = FastAPI(
    title="Banknote Authentication API",
    description="SVM Machine Learning Prediction API",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/")
def home():
    return {
        "message": "Welcome to Banknote Authentication API",
        "model_version": app.state.model_version
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": hasattr(app.state, "model")
    }


@app.post("/predict")
def predict(data: BanknoteInput):

    try:
        input_data = pd.DataFrame(
            [data.model_dump()],
            columns=app.state.features
        )

        model = app.state.model

        prediction = int(model.predict(input_data)[0])

        probabilities = model.predict_proba(input_data)[0]

        confidence = float(max(probabilities))

        probability_result = {
            str(int(label)): round(float(prob), 4)
            for label, prob in zip(
                model.classes_,
                probabilities
            )
        }

        return {
            "prediction": prediction,
            "confidence": round(confidence, 4),
            "probabilities": probability_result,
            "model_version": app.state.model_version
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )
