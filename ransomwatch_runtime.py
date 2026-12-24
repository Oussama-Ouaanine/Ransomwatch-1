"""Shared RansomWatch feature extraction for the notebooks and CSV pipeline."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

WINDOW = 5
STEP = 1
HISTORY = 20
FEATURES = [
    "total_events", "created", "modified", "renamed", "unique_files",
    "unique_extensions", "created_ratio", "modified_ratio", "renamed_ratio",
    "modified_per_s", "existing_modified", "extension_changes",
    "active_seconds", "files_20s", "sustained_seconds",
]


def window_features(win: pd.DataFrame, new_paths: set[str]) -> dict:
    """Summarize file metadata events inside one 5-second window."""
    if win.empty:
        return {name: 0 for name in FEATURES}
    n = max(len(win), 1)
    counts = win.event_type.value_counts()
    ext = lambda values: values.fillna("").map(lambda p: Path(str(p)).suffix.lower())
    modified = win[win.event_type == "modified"]
    moved = win[win.event_type == "moved"]
    touched = pd.concat([modified.path, moved.src_path], ignore_index=True)
    moved_src_ext = ext(moved.src_path)
    moved_dst_ext = ext(moved.path)
    return {
        "total_events": int(len(win)),
        "created": int(counts.get("created", 0)),
        "modified": int(counts.get("modified", 0)),
        "renamed": int(counts.get("moved", 0)),
        "unique_files": int(win.path.nunique()),
        "unique_extensions": int(ext(win.path).nunique()),
        "created_ratio": float(counts.get("created", 0) / n),
        "modified_ratio": float(counts.get("modified", 0) / n),
        "renamed_ratio": float(counts.get("moved", 0) / n),
        "modified_per_s": float(counts.get("modified", 0) / WINDOW),
        "existing_modified": int(touched[~touched.isin(new_paths)].nunique()),
        "extension_changes": int((moved_dst_ext.to_numpy() != moved_src_ext.to_numpy()).sum()),
    }


def features_at(observed: pd.DataFrame, end: float, new_paths: set[str]) -> dict:
    """Calculate current-window and persistence features at one time point."""
    bucket = (observed.timestamp * 10).astype("int64")
    observed = observed[~observed.assign(b=bucket).duplicated(["event_type", "path", "b"])]
    win = observed[(observed.timestamp > end - WINDOW) & (observed.timestamp <= end)]
    f = window_features(win, new_paths)
    hist = observed[(observed.timestamp > end - HISTORY) & (observed.timestamp <= end)
                    & (observed.event_type != "created") & ~observed.src_path.isin(new_paths)]
    first = hist.groupby("src_path").timestamp.min()
    touched = win[win.event_type != "created"]
    f["active_seconds"] = int(np.floor(end - touched.timestamp).nunique())
    f["files_20s"] = int(len(first))
    f["sustained_seconds"] = int(np.floor(end - first).nunique())
    return f


def extract_windows(events: pd.DataFrame) -> pd.DataFrame:
    """Build 5-second rolling windows every second from the raw event table."""
    if events.empty:
        return pd.DataFrame(columns=["session_id", "scenario", "window", "delay_s", "label", *FEATURES])
    rows = []
    for sid, session in events.groupby("session_id", sort=False):
        session = session.sort_values("timestamp").copy()
        activity_start = float(session.activity_start.iloc[0])
        last_event = float(session.timestamp.max())
        ends = np.arange(activity_start + STEP, last_event + WINDOW + 0.001, STEP)
        for index, end in enumerate(ends):
            if not ((session.timestamp > end - WINDOW) & (session.timestamp <= end)).any():
                continue
            observed = session[session.timestamp <= end]
            new_paths = set(observed.loc[observed.event_type == "created", "path"].astype(str))
            scenario = str(session.scenario.iloc[0])
            rows.append({
                "session_id": sid,
                "scenario": scenario,
                "window": index,
                "delay_s": max(0.0, float(end - activity_start)),
                "label": int(scenario == "mass_modification"),
                **features_at(observed, end, new_paths),
            })
    return pd.DataFrame(rows)
