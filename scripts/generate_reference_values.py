"""Generate reference_values.json: the training-time statistics needed so that
inference reproduces the notebook's feature engineering exactly.

The notebook computes these from the FULL communication / modification files:
  * price_gap    = price_change_usd - mean(price_change_usd)            (cell 24)
  * response_gap = cleaned response_time_hours - mean(cleaned)          (cell 28)
  * cleaning     = negatives -> NaN, IQR fences, clip, median fill      (cells 16-20)
The notebook only saved the two means (cell 121); the cleaning constants are
also required for uploaded batches, so they are saved here too.

Usage:
  python scripts/generate_reference_values.py \
      --modifications sample_data/booking_modifications.csv \
      --communications sample_data/communication_logs.csv
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def compute_reference(bm: pd.DataFrame, comm: pd.DataFrame) -> dict:
    price_mean = float(bm["price_change_usd"].mean())             # NaN skipped

    r = comm["response_time_hours"].astype(float).copy()
    r[r < 0] = np.nan                                              # cell 16
    q1, q3 = r.quantile(0.25), r.quantile(0.75)                    # cell 17
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr                  # cell 18
    clip_lower = max(lower, 0)
    r = r.clip(lower=clip_lower, upper=upper)                      # cell 19
    median = float(r.median())
    r = r.fillna(median)                                           # cell 20
    return {
        "price_mean": price_mean,
        "response_mean": float(r.mean()),
        "response_q1": float(q1), "response_q3": float(q3),
        "response_lower_fence": float(lower), "response_upper_fence": float(upper),
        "response_clip_lower": float(clip_lower), "response_clip_upper": float(upper),
        "response_median_after_clip": median,
        "n_modification_rows": int(len(bm)), "n_communication_rows": int(len(comm)),
        "source": "Computed from the full training modification and communication files "
                  "using the notebook's exact cleaning steps (cells 16-20, 24, 28).",
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modifications", default=str(ROOT / "sample_data/booking_modifications.csv"))
    ap.add_argument("--communications", default=str(ROOT / "sample_data/communication_logs.csv"))
    ap.add_argument("--out", default=str(ROOT / "reference_values.json"))
    a = ap.parse_args()
    ref = compute_reference(pd.read_csv(a.modifications), pd.read_csv(a.communications))
    Path(a.out).write_text(json.dumps(ref, indent=2))
    print(json.dumps(ref, indent=2))
