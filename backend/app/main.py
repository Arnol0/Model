"""API del modelo de abandono de clientes (Online Retail).

Arrancar (desde la carpeta backend):   uvicorn app.main:app --reload --port 8000
"""
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BACKEND = Path(__file__).resolve().parent.parent
MODELOS = BACKEND / "models"
FRONTEND = Path(os.getenv("FRONTEND_DIR", BACKEND.parent / "frontend"))

ml = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    ml["modelo"] = joblib.load(MODELOS / "modelo.joblib")
    ml["ficha"] = json.loads((MODELOS / "metadata.json").read_text(encoding="utf-8"))
    yield
    ml.clear()


app = FastAPI(title="API de abandono de clientes - Online Retail", version="1.0", lifespan=lifespan)


class Cliente(BaseModel):
    """Variables exactas con las que se entreno el modelo Online Retail."""

    recencia_dias: float = Field(ge=0, examples=[180])
    frecuencia: int = Field(ge=1, examples=[1])
    gasto_total: float = Field(ge=0, examples=[120.0])
    unidades: int = Field(ge=1, examples=[20])
    productos_distintos: int = Field(ge=1, examples=[4])
    ticket_promedio: float = Field(ge=0, examples=[120.0])
    antiguedad_dias: float = Field(ge=0, examples=[180])
    cancelaciones: int = Field(ge=0, examples=[1])
    es_uk: Literal["Si", "No"] = Field(examples=["Si"])


class Prediccion(BaseModel):
    """Respuesta de la API."""

    abandona: bool
    probabilidad: float
    version_modelo: str


@app.get("/health")
def health():
    return {"estado": "ok", "modelo_cargado": "modelo" in ml}


@app.get("/model-info")
def model_info():
    return ml["ficha"]


@app.post("/predict", response_model=Prediccion)
def predict(cliente: Cliente):
    X = pd.DataFrame([cliente.model_dump()])[ml["ficha"]["variables"]]
    prob = float(ml["modelo"].predict_proba(X)[0, 1])
    return Prediccion(
        abandona=prob >= 0.5,
        probabilidad=round(prob, 3),
        version_modelo=ml["ficha"]["version_modelo"],
    )


if FRONTEND.exists():
    app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")