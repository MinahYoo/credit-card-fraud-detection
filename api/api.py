import lightgbm as lgb
from fastapi import FastAPI
from pydantic import create_model

from feature_processor import PARAMS, ROOT, V_COLUMNS, to_features

app = FastAPI(title="실시간 신용카드 사기 탐지 API (LightGBM)")
model = lgb.Booster(model_file=ROOT / "data" / "lightgbm.txt")

Transaction = create_model(
    "Transaction", Time=(float, ...), Amount=(float, ...), **{v: (float, ...) for v in V_COLUMNS}
)


@app.post("/predict_fraud")
def predict_fraud(transaction: Transaction):
    probability = float(model.predict(to_features(transaction.model_dump()))[0])
    threshold = PARAMS["lgbm_cutoff"]
    return {
        "is_fraud": int(probability >= threshold),
        "probability_fraud": probability,
        "threshold_used": threshold,
        "model": "LightGBM",
    }
