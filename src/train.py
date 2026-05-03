from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold

from .features import CAT_COLS, TARGET, build_train_test
from .predict import save_submission


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
SUBMISSION_DIR = ROOT_DIR / "submission"

CAT_PARAMS = {
    "depth": 6,
    "learning_rate": 0.03,
    "l2_leaf_reg": 7,
    "bagging_temperature": 0.5,
}
SEEDS = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53]


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def train_catboost_ensemble(
    X: pd.DataFrame,
    X_test: pd.DataFrame,
    y_log: pd.Series,
    *,
    seeds: list[int] | None = None,
    n_splits: int = 5,
    iterations: int = 20_000,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, CatBoostRegressor]:
    seeds = seeds or SEEDS
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    oof_seed_list = []
    test_seed_list = []
    last_model = None

    for seed in seeds:
        oof = np.zeros(len(X))
        pred_test = np.zeros(len(X_test))

        for tr_idx, val_idx in kf.split(X):
            X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
            y_tr, y_val = y_log.iloc[tr_idx], y_log.iloc[val_idx]

            model = CatBoostRegressor(
                iterations=iterations,
                loss_function="RMSE",
                random_seed=seed,
                verbose=False,
                early_stopping_rounds=500,
                **CAT_PARAMS,
            )
            model.fit(
                X_tr,
                y_tr,
                eval_set=(X_val, y_val),
                cat_features=CAT_COLS,
                use_best_model=True,
            )

            oof[val_idx] = model.predict(X_val)
            pred_test += model.predict(X_test) / n_splits
            last_model = model

        oof_seed_list.append(oof)
        test_seed_list.append(pred_test)

    if last_model is None:
        raise RuntimeError("No model was trained.")

    return np.vstack(oof_seed_list), np.vstack(test_seed_list), last_model


def print_cv_summary(y_log: pd.Series, y_real: pd.Series, oof_mat: np.ndarray) -> dict[str, float]:
    oof_mean = oof_mat.mean(axis=0)
    oof_median = np.median(oof_mat, axis=0)

    scores = {
        "mean_raw": rmse(y_real, np.expm1(oof_mean)),
        "median_raw": rmse(y_real, np.expm1(oof_median)),
        "mean_round": rmse(y_real, np.round(np.expm1(oof_mean))),
        "mean_log": rmse(y_log, oof_mean),
        "median_log": rmse(y_log, oof_median),
    }

    print("\n[OOF RMSE]")
    print(f"MEAN   | RMSE LOG: {scores['mean_log']:.6f} | RMSE REAL: {scores['mean_raw']:.6f}")
    print(f"MEDIAN | RMSE LOG: {scores['median_log']:.6f} | RMSE REAL: {scores['median_raw']:.6f}")
    print(f"ROUND  | RMSE REAL: {scores['mean_round']:.6f}")
    print("\n[BEST METHOD]", min(["mean_raw", "median_raw", "mean_round"], key=scores.get))

    return scores


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    sample_submission = pd.read_csv(DATA_DIR / "sample_submission.csv")

    X, X_test, y_log, y_real = build_train_test(train, test)
    oof_mat, test_mat, model = train_catboost_ensemble(X, X_test, y_log)

    np.save(PROCESSED_DIR / "oof_seed12_log.npy", oof_mat)
    np.save(PROCESSED_DIR / "test_seed12_log.npy", test_mat)
    model.save_model(PROCESSED_DIR / "catboost_last_model.cbm")

    print_cv_summary(y_log, y_real, oof_mat)
    save_submission(test_mat, sample_submission, SUBMISSION_DIR / "submission.csv", target=TARGET)


if __name__ == "__main__":
    main()
