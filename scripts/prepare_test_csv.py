"""Create the deterministic session-held-out CSV used by the RansomWatch demo.

Run from the project root:
    python scripts/prepare_test_csv.py

The split is made on session_id (not rows), so overlapping windows from a
session cannot appear in both the training and test partitions.
"""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
SEED = 42
TEST_SIZE = 0.30
FEATURES = [
    "total_events", "created", "modified", "renamed", "unique_files",
    "unique_extensions", "created_ratio", "modified_ratio", "renamed_ratio",
    "modified_per_s", "existing_modified", "extension_changes",
    "active_seconds", "files_20s", "sustained_seconds",
]
COLUMNS = ["session_id", "scenario", "window", "delay_s", "label", *FEATURES]


def main() -> None:
    source = DATA / "windows.csv"
    if not source.exists():
        raise FileNotFoundError(
            f"{source} is missing. Run 02_eda.ipynb after collecting events first."
        )
    windows = pd.read_csv(source)
    missing = sorted(set(COLUMNS).difference(windows.columns))
    if missing:
        raise ValueError(f"Missing columns in windows.csv: {missing}")
    windows = windows[COLUMNS].dropna().copy()
    windows["label"] = windows["label"].astype(int)

    sessions = (windows[["session_id", "scenario"]]
                .drop_duplicates().sort_values("session_id").reset_index(drop=True))
    train_ids, test_ids = train_test_split(
        sessions["session_id"],
        test_size=TEST_SIZE,
        stratify=sessions["scenario"],
        random_state=SEED,
    )
    split = pd.DataFrame({
        "session_id": list(train_ids) + list(test_ids),
        "split": ["train"] * len(train_ids) + ["test"] * len(test_ids),
    })
    test = windows[windows.session_id.isin(set(test_ids))].copy()
    if set(train_ids).intersection(set(test_ids)):
        raise AssertionError("Session leakage detected in the split.")

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    split.to_csv(ARTIFACTS / "session_split.csv", index=False)
    test.to_csv(DATA / "test_windows.csv", index=False)
    print("CSV test file created:", DATA / "test_windows.csv")
    print(f"Test windows: {len(test):,} | test sessions: {test.session_id.nunique():,}")
    print("Test class counts:", test.label.value_counts().sort_index().to_dict())
    print("Session split:", split.split.value_counts().to_dict())


if __name__ == "__main__":
    main()
