import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PARAMS = json.loads((ROOT / "data" / "params.json").read_text())

V_COLUMNS = [f"V{i}" for i in range(1, 29)]
FEATURES = V_COLUMNS + ["Amount", "hour", "hour_sin", "hour_cos", "high_amount", "night"]


def to_features(transaction: dict) -> np.ndarray:
    """거래 한 건을 학습 때와 같은 순서의 34개 변수로 바꾼다."""
    amount = transaction["Amount"]
    hour = (transaction["Time"] // 3600) % 24
    values = [transaction[v] for v in V_COLUMNS] + [
        (amount - PARAMS["amount_mean"]) / PARAMS["amount_sd"],
        hour,
        np.sin(2 * np.pi * hour / 24),
        np.cos(2 * np.pi * hour / 24),
        int(amount > PARAMS["amount_cut"]),
        int(1 <= hour < 3),
    ]
    return np.array([values], dtype=float)
