import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from api import app, model
from feature_processor import FEATURES, PARAMS, ROOT, V_COLUMNS, to_features

client = TestClient(app)
raw = pd.read_csv(ROOT / "data" / "creditcard.csv")
test = pd.read_csv(ROOT / "data" / "test.csv")


def with_original(rows):
    """R에서 전처리한 행과 원본 거래를 V1~V28로 짝짓는다. 원본에 중복이 있는 거래는 뺀다."""
    unique = raw.drop_duplicates(V_COLUMNS, keep=False)
    pairs = rows.round(8).merge(unique.round(8), on=V_COLUMNS, suffixes=("", "_raw"))
    return [(row[FEATURES], {**row[V_COLUMNS], "Time": row["Time"], "Amount": row["Amount_raw"]})
            for _, row in pairs.iterrows()]


def test_features_match_r():
    pairs = with_original(test.sample(200, random_state=0))
    assert len(pairs) > 150
    for expected, transaction in pairs:
        got = to_features(transaction)[0]
        np.testing.assert_allclose(got, expected.to_numpy(dtype=float), atol=1e-6)


def test_api_matches_model():
    rows = pd.concat([test[test["Class"] == "fraud"], test[test["Class"] == "normal"].head(20)])
    for _, body in with_original(rows):
        answer = client.post("/predict_fraud", json=body).json()
        want = model.predict(to_features(body))[0]
        assert np.isclose(answer["probability_fraud"], want)
        assert answer["is_fraud"] == int(want >= PARAMS["lgbm_cutoff"])


def test_missing_field_is_rejected():
    assert client.post("/predict_fraud", json={"Time": 0, "Amount": 1}).status_code == 422
