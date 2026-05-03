from __future__ import annotations

import platform
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager, rcParams
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold


def setup_korean_font() -> str | None:
    """Set a Korean font for matplotlib and install Nanum only in Colab when needed."""
    candidates = ["AppleGothic", "Malgun Gothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans KR"]
    installed = {font.name for font in font_manager.fontManager.ttflist}

    for font_name in candidates:
        if font_name in installed:
            rcParams["font.family"] = font_name
            rcParams["axes.unicode_minus"] = False
            return font_name

    is_colab = "google.colab" in sys.modules
    if is_colab and platform.system() == "Linux":
        subprocess.run(
            ["apt-get", "-qq", "install", "fonts-nanum"],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        nanum_path = Path("/usr/share/fonts/truetype/nanum/NanumGothic.ttf")
        if nanum_path.exists():
            font_manager.fontManager.addfont(str(nanum_path))
            rcParams["font.family"] = "NanumGothic"
            rcParams["axes.unicode_minus"] = False
            return "NanumGothic"

    rcParams["axes.unicode_minus"] = False
    return None


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def plot_oof_diagnostics(y_real: pd.Series, y_log: pd.Series, oof_mat: np.ndarray) -> None:
    oof_mean = oof_mat.mean(axis=0)
    oof_median = np.median(oof_mat, axis=0)

    pred_mean_real = np.expm1(oof_mean)
    pred_median_real = np.expm1(oof_median)
    pred_round_real = np.round(pred_mean_real)

    rmse_mean_real = rmse(y_real, pred_mean_real)
    rmse_median_real = rmse(y_real, pred_median_real)
    rmse_round_real = rmse(y_real, pred_round_real)

    resid = pred_mean_real - y_real.values

    fig = plt.figure(figsize=(15, 4))

    ax1 = plt.subplot(1, 3, 1)
    ax1.scatter(y_real, pred_mean_real, s=10, alpha=0.25)
    mx = float(max(np.max(y_real), np.max(pred_mean_real)))
    ax1.plot([0, mx], [0, mx])
    ax1.set_title(f"OOF: y vs pred (mean)\nRMSE={rmse_mean_real:.4f}")
    ax1.set_xlabel("y (real)")
    ax1.set_ylabel("pred (real)")

    ax2 = plt.subplot(1, 3, 2)
    ax2.hist(resid, bins=60)
    ax2.set_title("Residual Histogram\n(pred - y)")
    ax2.set_xlabel("Residual")
    ax2.set_ylabel("Count")

    ax3 = plt.subplot(1, 3, 3)
    ax3.scatter(y_real, resid, s=10, alpha=0.25)
    ax3.axhline(0)
    ax3.set_title("Residual vs y\n(check high-y errors)")
    ax3.set_xlabel("y (real)")
    ax3.set_ylabel("Residual (pred - y)")

    plt.tight_layout()
    plt.show()

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    fold_rmses = [rmse(y_real.iloc[val_idx], pred_mean_real[val_idx]) for _, val_idx in kf.split(y_real)]

    fig = plt.figure(figsize=(12, 4))

    ax1 = plt.subplot(1, 2, 1)
    ax1.bar(np.arange(1, 6), fold_rmses)
    ax1.set_title(f"Fold-wise RMSE (OOF mean)\nmean={np.mean(fold_rmses):.4f}")
    ax1.set_xlabel("Fold")
    ax1.set_ylabel("RMSE")

    ax2 = plt.subplot(1, 2, 2)
    names = ["mean_raw", "median_raw", "mean_round"]
    vals = [rmse_mean_real, rmse_median_real, rmse_round_real]
    ax2.bar(names, vals)
    ax2.set_title("Aggregation Method Comparison\n(OOF RMSE, real)")
    ax2.set_ylabel("RMSE")

    plt.tight_layout()
    plt.show()


def plot_feature_importance(model, feature_names: list[str] | pd.Index, top_n: int = 15) -> None:
    fi = model.get_feature_importance()
    feat_imp = pd.Series(fi, index=feature_names).sort_values(ascending=True)

    plt.figure(figsize=(10, 6))
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, top_n))
    feat_imp.tail(top_n).plot(kind="barh", color=colors)
    plt.title(f"Feature Importance (Top {top_n})")
    plt.xlabel("Importance Score")
    plt.grid(axis="x", linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.show()
