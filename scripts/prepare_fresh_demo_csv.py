"""Prepare an independent, blind RansomWatch demo dataset.

This script does NOT train a model and does NOT split the original windows.csv.
It converts a separately generated raw event corpus into model features and
writes two files:
  data/demo_unseen_input.csv       -> feature input only; no label/scenario
  data/demo_unseen_ground_truth.csv -> labels kept separate for evaluation

Run from the project root:
    python scripts/prepare_fresh_demo_csv.py
"""
from pathlib import Path
import hashlib
import json
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ransomwatch_runtime import FEATURES, extract_windows  # noqa: E402

DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
SOURCE = DATA / "demo_unseen_events.csv"
TRAIN_SOURCE = DATA / "events.csv"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    if not SOURCE.exists():
        raise FileNotFoundError(f"Missing independent event corpus: {SOURCE}")
    if not TRAIN_SOURCE.exists():
        raise FileNotFoundError(f"Missing training event corpus: {TRAIN_SOURCE}")

    events = pd.read_csv(SOURCE)
    required_event_cols = {
        "timestamp", "event_type", "path", "src_path", "session_id",
        "scenario", "session_start", "activity_start",
    }
    missing = sorted(required_event_cols.difference(events.columns))
    if missing:
        raise ValueError(f"Raw demo events are missing columns: {missing}")

    train_sessions = set(pd.read_csv(TRAIN_SOURCE, usecols=["session_id"])
                         .session_id.astype(str).unique())
    demo_sessions = set(events.session_id.astype(str).unique())
    overlap = sorted(train_sessions.intersection(demo_sessions))
    if overlap:
        raise RuntimeError(
            f"Demo data is not independent: {len(overlap)} session IDs overlap training data."
        )

    windows = extract_windows(events)
    if windows.empty:
        raise RuntimeError("Feature extraction returned zero windows.")
    if windows.session_id.nunique() != len(demo_sessions):
        missing_sessions = sorted(demo_sessions - set(windows.session_id.astype(str)))
        if missing_sessions:
            print(f"Warning: sessions without extractable windows: {missing_sessions}")
    missing_features = sorted(set(FEATURES).difference(windows.columns))
    if missing_features:
        raise RuntimeError(f"Feature extractor did not create: {missing_features}")
    if windows[FEATURES].isna().any().any():
        raise RuntimeError("Extracted demo features contain NaN values.")

    # The model receives only this input file. No label or scenario is present.
    input_columns = ["session_id", "window", "delay_s", *FEATURES]
    truth_columns = ["session_id", "window", "scenario", "label"]
    input_path = DATA / "demo_unseen_input.csv"
    truth_path = DATA / "demo_unseen_ground_truth.csv"
    audit_path = DATA / "demo_unseen_labeled_audit.csv"

    windows[input_columns].to_csv(input_path, index=False)
    windows[truth_columns].to_csv(truth_path, index=False)
    windows[[*truth_columns[:3], "delay_s", "label", *FEATURES]].to_csv(audit_path, index=False)

    # Defensive checks: keys must align one-to-one and labels remain separate.
    model_input = pd.read_csv(input_path)
    truth = pd.read_csv(truth_path)
    keys = ["session_id", "window"]
    if model_input.duplicated(keys).any() or truth.duplicated(keys).any():
        raise RuntimeError("Duplicate (session_id, window) keys found in demo CSVs.")
    if len(model_input) != len(truth):
        raise RuntimeError("Input and truth CSV row counts do not match.")
    if {"label", "scenario"}.intersection(model_input.columns):
        raise RuntimeError("Blind model input unexpectedly contains labels or scenario names.")

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    class_counts = {str(int(k)): int(v) for k, v in truth.label.value_counts().sort_index().items()}
    scenario_sessions = (truth[["session_id", "scenario", "label"]]
                         .drop_duplicates().groupby(["scenario", "label"]).size())
    manifest = {
        "source_file": SOURCE.name,
        "source_sha256": sha256(SOURCE),
        "training_source_file": TRAIN_SOURCE.name,
        "demo_sessions": int(events.session_id.nunique()),
        "training_sessions": int(len(train_sessions)),
        "overlapping_session_ids": int(len(overlap)),
        "windows": int(len(windows)),
        "features": list(FEATURES),
        "window_class_counts": class_counts,
        "scenario_session_counts": {
            f"{scenario}|label={int(label)}": int(count)
            for (scenario, label), count in scenario_sessions.items()
        },
        "model_input_file": input_path.name,
        "ground_truth_file": truth_path.name,
        "note": (
            "Independent synthetic sessions generated with a separate seed. "
            "The model input contains no label or scenario column. Ground truth "
            "is joined only after prediction for evaluation."
        ),
    }
    (ARTIFACTS / "demo_unseen_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    print("Independent blind demo CSVs created:")
    print(f"  Model input : {input_path}")
    print(f"  Ground truth: {truth_path}")
    print(f"  Audit copy  : {audit_path}")
    print(f"  Windows: {len(windows):,} | sessions: {events.session_id.nunique():,}")
    print(f"  Class counts (truth only): {class_counts}")
    print(f"  Session overlap with training corpus: {len(overlap)}")
    print("  The model input file contains no label or scenario columns.")


if __name__ == "__main__":
    main()
