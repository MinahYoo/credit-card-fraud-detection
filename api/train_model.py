import lightgbm as lgb
import pandas as pd

from feature_processor import FEATURES, PARAMS, ROOT

MODEL_PATH = ROOT / "data" / "lightgbm.txt"


def main():
    train = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")

    # R/03_models.R의 LightGBM과 같은 설정
    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        colsample_bytree=0.8,
        subsample=0.8,
        subsample_freq=1,
        reg_lambda=10,
        scale_pos_weight=PARAMS["scale_pos_weight"],
        random_state=123,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(train[FEATURES].to_numpy(), train["Class"] == "fraud")
    model.booster_.save_model(MODEL_PATH)

    fraud = (test["Class"] == "fraud").to_numpy()
    flagged = model.predict_proba(test[FEATURES].to_numpy())[:, 1] >= PARAMS["lgbm_cutoff"]
    print(f"민감도 {flagged[fraud].mean():.3f}, 특이도 {(~flagged[~fraud]).mean():.4f}")


if __name__ == "__main__":
    main()
