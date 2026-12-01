"""Prepare the CDC Diabetes Health Indicators (BRFSS 2015) data boundary.

Reads the raw public CSV, adds a synthetic ``respondent_id`` (the BRFSS
extract is deidentified and ships without an identifier), writes the
analysis copy under ``data/local/``, and emits a small stratified,
CI-safe fixture under ``data/fixtures/``.

Usage:
    uv run python scripts/prepare_diabetes_data.py RAW_CSV_PATH
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pandas as pd

EXPECTED_COLUMNS = [
    "Diabetes_binary", "HighBP", "HighChol", "CholCheck", "BMI", "Smoker",
    "Stroke", "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
    "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth",
    "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income",
]
EXPECTED_ROWS = 253_680
FIXTURE_ROWS_PER_CLASS = 400
RANDOM_STATE = 438

ROOT = Path(__file__).resolve().parents[1]
LOCAL_PATH = ROOT / "data" / "local" / "diabetes_brfss2015.csv"
FIXTURE_PATH = ROOT / "data" / "fixtures" / "diabetes_brfss2015_fixture.csv"


def main(raw_csv: str) -> None:
    raw_path = Path(raw_csv)
    frame = pd.read_csv(raw_path)

    if list(frame.columns) != EXPECTED_COLUMNS:
        raise SystemExit(f"Unexpected schema: {list(frame.columns)}")
    if len(frame) != EXPECTED_ROWS:
        raise SystemExit(f"Expected {EXPECTED_ROWS} rows, found {len(frame)}")
    if frame.isna().any().any():
        raise SystemExit("Raw extract unexpectedly contains missing values")

    digest = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    print(f"raw sha256: {digest}")

    # The published extract carries no identifier; BRFSS respondents are
    # deidentified. A positional identifier is synthetic and must never be
    # interpreted as a stable subject key across dataset versions.
    frame.insert(0, "respondent_id", range(len(frame)))

    LOCAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(LOCAL_PATH, index=False)
    print(f"analysis copy: {LOCAL_PATH} ({len(frame)} rows)")

    # Stratified fixture: preserves both target classes and full schema while
    # remaining small enough to commit. It verifies structure, not science.
    parts = [
        group.sample(
            n=min(FIXTURE_ROWS_PER_CLASS, len(group)),
            random_state=RANDOM_STATE,
        )
        for _, group in frame.groupby("Diabetes_binary")
    ]
    fixture = (
        pd.concat(parts).sort_values("respondent_id").reset_index(drop=True)
    )
    FIXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fixture.to_csv(FIXTURE_PATH, index=False)
    print(f"fixture: {FIXTURE_PATH} ({len(fixture)} rows)")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
