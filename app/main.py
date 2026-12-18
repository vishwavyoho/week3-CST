from fastapi import FastAPI
from pydantic import BaseModel, Field
from pathlib import Path
from contextlib import asynccontextmanager

import joblib

root = Path(__file__).resolve().parent.parent

models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    models["category"] = joblib.load(
        root / "models" / "category_model.joblib"
    )

    models["priority"] = joblib.load(
        root / "models" / "priority_model.joblib"
    )

    yield

    models.clear()

app = FastAPI(
    title="Customer Support Ticket Classifier",
    version="1.0.0",
    lifespan=lifespan
)

class Ticket(BaseModel):
    text: str = Field(min_length=1, pattern=r"\S")

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "models_loaded": len(models) == 2
    }

@app.post("/predict")
def predict(ticket: Ticket):

    text = ticket.text.lower().strip()

    category = models["category"].predict([text])[0]

    priority = models["priority"].predict([text])[0]

    category_confidence = models[
        "category"
    ].predict_proba([text]).max()

    priority_confidence = models[
        "priority"
    ].predict_proba([text]).max()

    confidence = min(
        category_confidence,
        priority_confidence
    )

    return {
        "category": str(category),
        "priority": str(priority),
        "confidence": round(float(confidence), 4)
    }
