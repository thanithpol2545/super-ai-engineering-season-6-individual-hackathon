"""
Heart Disease Prediction — F2-optimized pipeline.

Metric: F2-score on the positive class ("Yes").  F2 weights recall 4x over
precision, so the threshold is tuned to maximize F2 directly on out-of-fold
predictions (the prior solution tuned F1, which under-predicts positives).

Model: LightGBM + CatBoost, 5-fold StratifiedKFold, probabilities averaged.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import fbeta_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

import lightgbm as lgb
from catboost import CatBoostClassifier, Pool

ROOT = Path(__file__).resolve().parent
TARGET = "History of HeartDisease or Attack"
ID = "ID"
SEED = 42
N_SPLITS = 5

BINARY_COLS = [
    "High Blood Pressure", "Told High Cholesterol", "Cholesterol Checked",
    "Smoked 100+ Cigarettes", "Diagnosed Stroke", "Diagnosed Diabetes",
    "Leisure Physical Activity", "Heavy Alcohol Consumption",
    "Health Care Coverage", "Doctor Visit Cost Barrier", "Difficulty Walking",
    "Vegetable or Fruit Intake (1+ per Day)",
]
GENERAL_HEALTH_ORDER = {"Very Poor": 0, "Poor": 1, "Fair": 2, "Good": 3, "Excellent": 4}
EDUCATION_ORDER = {
    "Never attended school": 0, "Elementary": 1, "Some high school": 2,
    "High school graduate": 3, "Some college or technical school": 4,
    "College graduate": 5,
}
INCOME_ORDER = {
    "Less than $10,000": 0, "($10,000 to less than $15,000": 1,
    "$15,000 to less than $20,000": 2, "$20,000 to less than $25,000": 3,
    "$25,000 to less than $35,000": 4, "$35,000 to less than $50,000": 5,
    "$50,000 to less than $75,000": 6, "$75,000 or more": 7,
}
# risk factors used for the comorbidity count
RISK_COLS = [
    "High Blood Pressure", "Told High Cholesterol", "Smoked 100+ Cigarettes",
    "Diagnosed Stroke", "Diagnosed Diabetes", "Difficulty Walking",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for c in BINARY_COLS:
        out[c] = df[c].map({"Yes": 1, "No": 0})
    out["Sex"] = df["Sex"].map({"Female": 0, "Male": 1})
    out["General Health"] = df["General Health"].map(GENERAL_HEALTH_ORDER)
    out["Education Level"] = df["Education Level"].map(EDUCATION_ORDER)
    out["Income Level"] = df["Income Level"].map(INCOME_ORDER)
    out["Body Mass Index"] = df["Body Mass Index"]
    out["Age"] = df["Age"]

    # engineered
    out["bmi_missing"] = df["Body Mass Index"].isna().astype(int)
    out["chol_missing"] = df["Told High Cholesterol"].isna().astype(int)
    out["comorbidity_count"] = sum(df[c].map({"Yes": 1, "No": 0}).fillna(0) for c in RISK_COLS)
    out["bad_health_flag"] = (out["General Health"] <= 1).astype(int)  # Very Poor / Poor
    out["age_x_genhealth"] = out["Age"] * (4 - out["General Health"].fillna(2))
    out["bmi_age"] = out["Body Mass Index"] * out["Age"]
    return out


def main() -> None:
    train = pd.read_csv(ROOT / "train.csv")
    test = pd.read_csv(ROOT / "test.csv")
    sample = pd.read_csv(ROOT / "sample_submission.csv")

    train = train.dropna(subset=[TARGET]).reset_index(drop=True)
    y = train[TARGET].map({"No": 0, "Yes": 1}).astype(int).values

    X = build_features(train)
    X_test = build_features(test)
    feats = list(X.columns)
    print(f"train: {X.shape}  test: {X_test.shape}  pos_rate: {y.mean():.4f}")

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof_lgb = np.zeros(len(X))
    oof_cat = np.zeros(len(X))
    test_lgb = np.zeros(len(X_test))
    test_cat = np.zeros(len(X_test))

    pos_weight = (y == 0).sum() / (y == 1).sum()

    for fold, (tr, vl) in enumerate(skf.split(X, y)):
        # ---- LightGBM ----
        lgbm = lgb.LGBMClassifier(
            objective="binary", n_estimators=3000, learning_rate=0.02,
            num_leaves=63, max_depth=-1, min_child_samples=80,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_alpha=0.5, reg_lambda=2.0, random_state=SEED, n_jobs=-1, verbose=-1,
        )
        lgbm.fit(
            X.iloc[tr], y[tr],
            eval_set=[(X.iloc[vl], y[vl])], eval_metric="auc",
            callbacks=[lgb.early_stopping(150, verbose=False)],
        )
        oof_lgb[vl] = lgbm.predict_proba(X.iloc[vl])[:, 1]
        test_lgb += lgbm.predict_proba(X_test)[:, 1] / N_SPLITS

        # ---- CatBoost ----
        cat = CatBoostClassifier(
            loss_function="Logloss", eval_metric="AUC", iterations=3000,
            learning_rate=0.03, depth=6, l2_leaf_reg=6.0, random_seed=SEED,
            od_type="Iter", od_wait=150, verbose=False, allow_writing_files=False,
        )
        cat.fit(X.iloc[tr], y[tr], eval_set=(X.iloc[vl], y[vl]), use_best_model=True)
        oof_cat[vl] = cat.predict_proba(X.iloc[vl])[:, 1]
        test_cat += cat.predict_proba(X_test)[:, 1] / N_SPLITS

        print(f"fold {fold}  lgb_auc={roc_auc_score(y[vl], oof_lgb[vl]):.4f}"
              f"  cat_auc={roc_auc_score(y[vl], oof_cat[vl]):.4f}")

    print(f"\nOOF AUC  lgb={roc_auc_score(y, oof_lgb):.4f}  cat={roc_auc_score(y, oof_cat):.4f}")

    # ---- ensemble weight search (on OOF AUC) ----
    best_w, best_auc = 0.5, 0.0
    for w in np.linspace(0, 1, 11):
        a = roc_auc_score(y, w * oof_lgb + (1 - w) * oof_cat)
        if a > best_auc:
            best_auc, best_w = a, w
    oof = best_w * oof_lgb + (1 - best_w) * oof_cat
    test_p = best_w * test_lgb + (1 - best_w) * test_cat
    print(f"ensemble  w_lgb={best_w:.2f}  OOF AUC={best_auc:.4f}")

    # ---- F2 threshold tuning on OOF ----
    ths = np.linspace(0.02, 0.95, 466)
    rows = []
    for t in ths:
        pred = (oof >= t).astype(int)
        rows.append({
            "t": t,
            "f2": fbeta_score(y, pred, beta=2, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "prec": precision_score(y, pred, zero_division=0),
            "rec": recall_score(y, pred, zero_division=0),
            "pos_rate": pred.mean(),
        })
    tdf = pd.DataFrame(rows)
    best = tdf.loc[tdf["f2"].idxmax()]
    best_f1 = tdf.loc[tdf["f1"].idxmax()]
    print("\n--- F2-optimal (OOF) ---")
    print(best.to_string())
    print("\n--- F1-optimal (OOF, for reference) ---")
    print(best_f1.to_string())

    t_f2 = float(best["t"])
    oof_pos_rate = float(best["pos_rate"])

    # (a) raw-threshold submission
    sub = sample.copy()
    sub[TARGET] = np.where(test_p >= t_f2, "Yes", "No")
    sub.to_csv(ROOT / "submission_f2.csv", index=False)

    # (b) quantile-matched submission: test preds are 5-fold averages (smoother),
    #     so match the OOF-optimal POSITIVE RATE rather than the raw threshold.
    t_quantile = float(np.quantile(test_p, 1 - oof_pos_rate))
    sub_q = sample.copy()
    sub_q[TARGET] = np.where(test_p >= t_quantile, "Yes", "No")
    sub_q.to_csv(ROOT / "submission_f2_quantile.csv", index=False)

    # save OOF + test proba for reproducibility / re-thresholding
    np.savez(ROOT / "oof_test_proba.npz", oof=oof, y=y, test=test_p)
    pd.DataFrame({ID: sample[ID], TARGET: test_p}).to_csv(ROOT / "submission_f2_proba.csv", index=False)
    print(f"\nquantile threshold={t_quantile:.4f} -> test pos rate="
          f"{(test_p >= t_quantile).mean():.4f} (target {oof_pos_rate:.4f})")

    metrics = {
        "oof_auc_lgb": float(roc_auc_score(y, oof_lgb)),
        "oof_auc_cat": float(roc_auc_score(y, oof_cat)),
        "ensemble_w_lgb": float(best_w),
        "oof_auc_ensemble": float(best_auc),
        "f2_threshold": t_f2,
        "oof_f2": float(best["f2"]),
        "oof_f1_at_f2_threshold": float(best["f1"]),
        "oof_precision": float(best["prec"]),
        "oof_recall": float(best["rec"]),
        "test_pos_rate_raw": float((test_p >= t_f2).mean()),
        "oof_optimal_pos_rate": oof_pos_rate,
        "quantile_threshold": t_quantile,
        "test_pos_rate_quantile": float((test_p >= t_quantile).mean()),
        "f1_optimal_threshold": float(best_f1["t"]),
        "f1_optimal_f2": float(best_f1["f2"]),
    }
    (ROOT / "metrics_f2.json").write_text(json.dumps(metrics, indent=2))
    print("\n" + json.dumps(metrics, indent=2))
    print(f"\nwrote submission_f2_quantile.csv  test Yes rate={metrics['test_pos_rate_quantile']:.4f}")


if __name__ == "__main__":
    main()
