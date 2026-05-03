from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def make_submission(
    test_mat: np.ndarray,
    sample_submission: pd.DataFrame,
    *,
    target: str = "Calories_Burned",
) -> pd.DataFrame:
    test_mean = test_mat.mean(axis=0)
    pred_submit = np.clip(np.expm1(test_mean), 0, None)

    submission = sample_submission.copy()
    submission[target] = pred_submit
    return submission


def save_submission(
    test_mat: np.ndarray,
    sample_submission: pd.DataFrame,
    output_path: str | Path,
    *,
    target: str = "Calories_Burned",
) -> pd.DataFrame:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    submission = make_submission(test_mat, sample_submission, target=target)
    submission.to_csv(output_path, index=False)

    print("saved:", output_path)
    print("min/max:", submission[target].min(), submission[target].max())
    print(submission.head())
    return submission


def main() -> None:
    root_dir = Path(__file__).resolve().parents[1]
    processed_dir = root_dir / "data" / "processed"
    submission_dir = root_dir / "submission"

    test_mat = np.load(processed_dir / "test_seed12_log.npy")
    sample_submission = pd.read_csv(root_dir / "data" / "sample_submission.csv")
    save_submission(test_mat, sample_submission, submission_dir / "submission.csv")


if __name__ == "__main__":
    main()
