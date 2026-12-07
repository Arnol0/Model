"""Entrena el modelo de abandono de clientes (Online Retail) y lo guarda en models/.

Uso (desde la carpeta backend):   python train.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------- Rutas ----------
RAIZ = Path(__file__).resolve().parent
DATOS = RAIZ / "data" / "Online_Retail.csv"      # cambia el nombre si tu archivo se llama distinto
SALIDA = RAIZ / "models"

# ---------- Fecha de corte ----------
CORTE = pd.Timestamp("2011-09-01")   # antes: variables; desde aqui: objetivo

# ---------- Columnas ----------
NUMERICAS = ["recencia_dias", "frecuencia", "gasto_total", "unidades",
             "productos_distintos", "ticket_promedio", "antiguedad_dias", "cancelaciones"]
CATEGORICAS = ["es_uk"]
OBJETIVO = "abandono"                # 1 = no volvio a comprar, 0 = volvio
COLUMNAS = ["InvoiceNo", "StockCode", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID", "Country"]


def leer_datos() -> pd.DataFrame:
    """Lee el CSV detectando solo el separador (, o ;) y la codificacion."""
    if not DATOS.exists():
        raise FileNotFoundError(f"No encuentro el archivo: {DATOS}\n"
                                f"Revisa que este en backend/data/ y el nombre sea exacto.")
    for codificacion in ("utf-8", "latin-1"):
        try:
            df = pd.read_csv(DATOS, sep=None, engine="python", encoding=codificacion,
                             dtype=str)   # todo como texto; se convierte abajo
            break
        except UnicodeDecodeError:
            continue
    faltan = [c for c in COLUMNAS if c not in df.columns]
    if faltan:
        raise KeyError(f"Faltan columnas {faltan}. Columnas encontradas: {list(df.columns)}")
    return df


def a_numero(serie: pd.Series) -> pd.Series:
    """'2,55' -> 2.55 (Excel en español guarda los decimales con coma)."""
    return pd.to_numeric(serie.str.replace(",", ".", regex=False).str.strip(), errors="coerce")


def a_fecha(serie: pd.Series) -> pd.Series:
    """Prueba los formatos de fecha mas comunes de Excel."""
    for formato in ("%d/%m/%Y %H:%M", "%m/%d/%Y %H:%M", "%d/%m/%Y %H:%M:%S",
                    "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        fechas = pd.to_datetime(serie, format=formato, errors="coerce")
        if fechas.notna().mean() > 0.99:
            return fechas
    return pd.to_datetime(serie, dayfirst=True, errors="coerce")


def construir_tabla(df: pd.DataFrame) -> pd.DataFrame:
    """Convierte transacciones en UNA FILA POR CLIENTE."""
    # 1. Tipos de dato correctos
    df = df.assign(
    Quantity=a_numero(df["Quantity"]),
    UnitPrice=a_numero(df["UnitPrice"]),
    CustomerID=a_numero(df["CustomerID"]),
    InvoiceDate=a_fecha(df["InvoiceDate"]),
    )
    print("Rango de fechas leido:", df["InvoiceDate"].min(), "->", df["InvoiceDate"].max(),
          "(debe ser 2010-12-01 -> 2011-12-09)")

    # 2. Sin cliente o sin fecha no hay perfil
    df = df.dropna(subset=["CustomerID", "InvoiceDate", "Quantity", "UnitPrice"]).copy()
    df["CustomerID"] = df["CustomerID"].astype(int)

    # 3. Cancelaciones (facturas con 'C') aparte de las ventas validas
    es_cancel = df["InvoiceNo"].str.upper().str.startswith("C")
    cancelaciones = df[es_cancel]
    ventas = df[~es_cancel & (df["Quantity"] > 0) & (df["UnitPrice"] > 0)].copy()
    ventas["importe"] = ventas["Quantity"] * ventas["UnitPrice"]

    # 4. Pasado (variables) y futuro (objetivo)
    pasado = ventas[ventas["InvoiceDate"] < CORTE]
    futuro = ventas[ventas["InvoiceDate"] >= CORTE]

     # 5. Variables RFM y otras, calculadas SOLO con el pasado
    cli = pasado.groupby("CustomerID").agg(
        ultima=("InvoiceDate", "max"), primera=("InvoiceDate", "min"),
        frecuencia=("InvoiceNo", "nunique"), gasto_total=("importe", "sum"),
        unidades=("Quantity", "sum"), productos_distintos=("StockCode", "nunique"),
        pais=("Country", lambda s: s.mode()[0]),
    )
    cli["recencia_dias"] = (CORTE - cli["ultima"]).dt.days
    cli["antiguedad_dias"] = (CORTE - cli["primera"]).dt.days
    cli["ticket_promedio"] = cli["gasto_total"] / cli["frecuencia"]
    canc = (cancelaciones[cancelaciones["InvoiceDate"] < CORTE]
            .groupby("CustomerID")["InvoiceNo"].nunique())
    cli["cancelaciones"] = canc.reindex(cli.index).fillna(0)
    cli["es_uk"] = np.where(cli["pais"] == "United Kingdom", "Si", "No")

    # 6. Objetivo: 1 si el cliente NO compro nada desde el corte
    cli[OBJETIVO] = (~cli.index.isin(futuro["CustomerID"].unique())).astype(int)
    return cli


def construir_pipeline() -> Pipeline:
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), NUMERICAS),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAS),
    ])
    return Pipeline([("pre", pre), ("modelo", LogisticRegression(max_iter=1000))])


def main() -> None:
    print("1/4 Leyendo", DATOS)
    df = leer_datos()
    print("    filas leidas:", len(df))

    print("2/4 Construyendo la tabla por cliente...")
    cli = construir_tabla(df)
    print("    clientes:", len(cli), "| abandono:", round(float(cli[OBJETIVO].mean()), 3))

    print("3/4 Entrenando...")
    X, y = cli[NUMERICAS + CATEGORICAS], cli[OBJETIVO]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    pipe = construir_pipeline().fit(X_tr, y_tr)

    metricas = {
        "accuracy": round(float(accuracy_score(y_te, pipe.predict(X_te))), 4),
        "roc_auc": round(float(roc_auc_score(y_te, pipe.predict_proba(X_te)[:, 1])), 4),
        "clientes": int(len(cli)),
        "pct_abandono": round(float(y.mean()), 4),
    }

    print("4/4 Guardando el modelo...")
    SALIDA.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, SALIDA / "modelo.joblib")
    ficha = {"version_modelo": "1.0", "sklearn": sklearn.__version__,
             "fecha_corte": str(CORTE.date()),
             "variables": NUMERICAS + CATEGORICAS, "metricas": metricas}
    (SALIDA / "metadata.json").write_text(json.dumps(ficha, indent=2), encoding="utf-8")
    print("Modelo guardado en", SALIDA / "modelo.joblib")
    print(json.dumps(ficha, indent=2))


if __name__ == "__main__":
    main()