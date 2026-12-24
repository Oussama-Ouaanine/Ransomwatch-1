"""Shared CSV inference and analyst triage helpers for RansomWatch.

The trained models and their feature/threshold definitions are not changed here.
This module only prepares uploaded CSVs, runs inference, and maps confirmed model
alerts back to event-level file/timestamp evidence when raw events are supplied.
"""
from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Any
import html

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.utils.validation import check_is_fitted
from sklearn.exceptions import NotFittedError
from sklearn.dummy import DummyClassifier

from ransomwatch_runtime import extract_windows, WINDOW

RAW_EVENT_COLUMNS = {"timestamp", "event_type", "path", "session_id"}
CONFIRM_WINDOWS = 2


def load_model_bundle(root: str | Path) -> dict[str, Any]:
    """Load the existing bundle and repair only an unfitted legacy Baseline.

    The repair uses only sessions marked ``train`` in the saved split. It never
    reads an uploaded/demo CSV and never refits Random Forest or XGBoost.
    """
    root = Path(root)
    model_path = root / "artifacts" / "model_bundle.joblib"
    if not model_path.exists():
        raise FileNotFoundError(
            "Model bundle not found. Run 03_model_selection.ipynb before the demo."
        )
    bundle = joblib.load(model_path)
    models = bundle["models"]
    if "Baseline" in models:
        try:
            check_is_fitted(models["Baseline"])
        except NotFittedError:
            split_path = root / "artifacts" / "session_split.csv"
            windows_path = root / "data" / "windows.csv"
            if not split_path.exists() or not windows_path.exists():
                raise FileNotFoundError(
                    "Baseline is unfitted. The training session split and data/windows.csv "
                    "are required to repair it safely. Run 03_model_selection.ipynb."
                )
            split = pd.read_csv(split_path)
            if not {"session_id", "split"}.issubset(split.columns):
                raise ValueError("session_split.csv must contain session_id and split.")
            train_ids = set(split.loc[split["split"].eq("train"), "session_id"])
            if not train_ids:
                raise ValueError("No training sessions were found in session_split.csv.")
            features = list(bundle["features"])
            cols = ["session_id", "label", *features]
            development = pd.read_csv(windows_path, usecols=cols)
            training = development[development["session_id"].isin(train_ids)]
            if training.empty or training["label"].nunique() < 2:
                raise ValueError("The saved training partition cannot fit the Baseline.")
            repaired = DummyClassifier(strategy="prior")
            repaired.fit(training[features], training["label"].astype(int))
            models["Baseline"] = repaired
            bundle["models"] = models
            joblib.dump(bundle, model_path, compress=3)
    for name, model in models.items():
        try:
            check_is_fitted(model)
        except NotFittedError as exc:
            raise RuntimeError(f"Model '{name}' is not fitted. Run notebook 03.") from exc
    return bundle


def _to_epoch(values: pd.Series, field_name: str) -> pd.Series:
    """Convert numeric epoch seconds or timestamp strings to epoch seconds."""
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.notna().all():
        numeric = numeric.astype(float)
        # Accept Unix epoch milliseconds as well as seconds.
        if numeric.abs().max() > 100_000_000_000:
            numeric = numeric / 1000.0
        return numeric
    parsed = pd.to_datetime(values, utc=True, errors="coerce")
    if parsed.isna().any():
        raise ValueError(
            f"'{field_name}' must contain Unix epoch seconds or parseable timestamps."
        )
    return parsed.astype("int64").astype(float) / 1_000_000_000.0


def _consistent_session_values(df: pd.DataFrame, column: str) -> pd.Series:
    counts = df.groupby("session_id", dropna=False)[column].nunique(dropna=False)
    inconsistent = counts[counts > 1]
    if not inconsistent.empty:
        raise ValueError(
            f"'{column}' must be consistent within each session. "
            f"Inconsistent sessions: {', '.join(map(str, inconsistent.index[:5]))}"
        )
    return df.groupby("session_id", sort=False)[column].first()


def prepare_uploaded_csv(df: pd.DataFrame, features: list[str]) -> dict[str, Any]:
    """Prepare either event-level telemetry or an already-windowed feature CSV.

    Event-level CSV is preferred for forensics because it contains timestamps
    and paths. A feature-only CSV remains accepted, but cannot reconstruct
    file names or exact timestamps unless those fields are included separately.
    """
    if df.empty:
        raise ValueError("The uploaded CSV is empty.")
    data = df.copy()
    data.columns = [str(c).strip() for c in data.columns]

    if RAW_EVENT_COLUMNS.issubset(data.columns):
        raw = data.copy()
        if raw["session_id"].isna().any():
            raise ValueError("Raw event CSV contains missing session_id values.")
        raw["session_id"] = raw["session_id"].astype(str)
        raw["timestamp"] = _to_epoch(raw["timestamp"], "timestamp")
        raw["path"] = raw["path"].fillna("").astype(str)
        if "src_path" not in raw:
            raw["src_path"] = ""
        raw["src_path"] = raw["src_path"].fillna("").astype(str)
        raw["event_type"] = raw["event_type"].fillna("").astype(str).str.strip().str.lower()
        raw["event_type"] = raw["event_type"].replace({"rename": "moved", "renamed": "moved"})

        has_truth = False
        truth_by_session = None
        if "label" in raw.columns:
            raw["label"] = pd.to_numeric(raw["label"], errors="raise").astype(int)
            if not raw["label"].isin([0, 1]).all():
                raise ValueError("The optional label column must contain only 0 or 1.")
            truth_by_session = _consistent_session_values(raw, "label").astype(int)
            has_truth = True
        elif "scenario" in raw.columns:
            raw["scenario"] = raw["scenario"].fillna("").astype(str)
            if raw["scenario"].str.strip().eq("").any():
                raise ValueError("scenario values cannot be blank when the column is supplied.")
            scenario_by_session = _consistent_session_values(raw, "scenario")
            # This is the project's target definition: mass_modification = 1.
            truth_by_session = scenario_by_session.eq("mass_modification").astype(int)
            has_truth = True

        if "activity_start" in raw.columns:
            raw["activity_start"] = _to_epoch(raw["activity_start"], "activity_start")
        else:
            raw["activity_start"] = raw.groupby("session_id")["timestamp"].transform("min")

        # Never pass scenario/label annotations into the feature extractor.
        # Its scenario field is set to a constant placeholder only because the
        # shared extractor returns a label column alongside its features.
        feature_events = raw.drop(columns=["scenario", "label"], errors="ignore").copy()
        feature_events["scenario"] = "__unlabeled__"
        windows = extract_windows(feature_events)
        if windows.empty:
            raise ValueError("No model windows could be extracted from this event CSV.")
        missing = sorted(set(features).difference(windows.columns))
        if missing:
            raise ValueError(f"Extracted event windows are missing model features: {missing}")
        activity_starts = raw.groupby("session_id")["activity_start"].first().to_dict()
        windows["session_id"] = windows["session_id"].astype(str)
        windows["window_end_epoch"] = (
            windows["session_id"].map(activity_starts).astype(float)
            + windows["delay_s"].astype(float)
        )
        windows["window_start_epoch"] = windows["window_end_epoch"] - float(WINDOW)
        if has_truth:
            windows_truth = windows["session_id"].map(truth_by_session).astype(int).to_numpy()
        else:
            windows_truth = None
        return {
            "input_type": "event-level",
            "windows": windows,
            "raw_events": raw,
            "has_truth": bool(has_truth),
            "truth": windows_truth,
            "features": features,
        }

    missing = sorted(set(features).difference(data.columns))
    if missing:
        raise ValueError(
            "CSV format not recognized. Upload raw event columns "
            "(timestamp, event_type, path, session_id) or a feature-window CSV. "
            f"Missing model features: {missing}"
        )

    windows = data.copy()
    if "session_id" not in windows:
        windows["session_id"] = "uploaded_dataset"
    windows["session_id"] = windows["session_id"].fillna("uploaded_dataset").astype(str)
    if "window" not in windows:
        windows["window"] = windows.groupby("session_id", sort=False).cumcount()
    if windows.duplicated(["session_id", "window"]).any():
        raise ValueError("Feature-window CSV has duplicate session_id/window keys.")

    has_truth = False
    truth = None
    if "label" in windows.columns:
        y = pd.to_numeric(windows["label"], errors="raise").astype(int)
        if not y.isin([0, 1]).all():
            raise ValueError("The optional label column must contain only 0 or 1.")
        truth = y.to_numpy(dtype=int)
        has_truth = True
    elif "scenario" in windows.columns:
        scenario = windows["scenario"].fillna("").astype(str)
        if scenario.str.strip().eq("").any():
            raise ValueError("scenario values cannot be blank when the column is supplied.")
        truth = scenario.eq("mass_modification").astype(int).to_numpy()
        has_truth = True

    if "window_end_epoch" in windows.columns:
        windows["window_end_epoch"] = _to_epoch(windows["window_end_epoch"], "window_end_epoch")
    elif "window_end" in windows.columns:
        windows["window_end_epoch"] = _to_epoch(windows["window_end"], "window_end")
    elif "timestamp" in windows.columns:
        windows["window_end_epoch"] = _to_epoch(windows["timestamp"], "timestamp")
    else:
        windows["window_end_epoch"] = np.nan

    if "window_start_epoch" in windows.columns:
        windows["window_start_epoch"] = _to_epoch(windows["window_start_epoch"], "window_start_epoch")
    elif "window_start" in windows.columns:
        windows["window_start_epoch"] = _to_epoch(windows["window_start"], "window_start")
    else:
        windows["window_start_epoch"] = windows["window_end_epoch"] - float(WINDOW)

    return {
        "input_type": "feature-windows",
        "windows": windows,
        "raw_events": None,
        "has_truth": bool(has_truth),
        "truth": truth,
        "features": features,
    }



def prepare_uploaded_pair(
    events_df: pd.DataFrame,
    windows_df: pd.DataFrame,
    features: list[str],
    ground_truth_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Validate a blind event/window pair and prepare model input + provenance.

    The classifier receives only ``windows_df`` (session/window keys, relative
    time, and the exact saved model features). ``events_df`` is used only to
    verify the pair and map alerts back to file paths and timestamps. Optional
    ground truth is kept separate and joined only after inference.
    """
    events = events_df.copy()
    windows_input = windows_df.copy()
    events.columns = [str(c).strip() for c in events.columns]
    windows_input.columns = [str(c).strip() for c in windows_input.columns]

    if {"label", "scenario"}.intersection(events.columns):
        raise ValueError(
            "The uploaded event CSV must be blind: remove label/scenario columns. "
            "Upload the separate ground-truth CSV only for evaluation."
        )
    if {"label", "scenario"}.intersection(windows_input.columns):
        raise ValueError(
            "The model window CSV must not contain label/scenario. "
            "Use demo_ground_truth.csv as the separate answer key."
        )

    event_prepared = prepare_uploaded_csv(events, features)
    if event_prepared["input_type"] != "event-level":
        raise ValueError(
            "The first file must be event telemetry with timestamp, event_type, path, and session_id."
        )
    window_prepared = prepare_uploaded_csv(windows_input, features)
    if window_prepared["input_type"] != "feature-windows":
        raise ValueError("The second file must be the window-feature CSV produced by the generator.")

    keys = ["session_id", "window"]
    required_window_columns = [*keys, "delay_s", *features]
    missing = [column for column in required_window_columns if column not in windows_input.columns]
    if missing:
        raise ValueError(f"Window CSV is missing required columns: {missing}")
    unexpected = [column for column in windows_input.columns if column not in required_window_columns]
    if unexpected:
        raise ValueError(
            "Window CSV must contain only session_id, window, delay_s, and the saved model features. "
            f"Unexpected columns: {unexpected}"
        )
    input_feature_order = [column for column in windows_input.columns if column in set(features)]
    if input_feature_order != list(features):
        raise ValueError("Window CSV feature columns are not in the saved training order.")

    model_windows = window_prepared["windows"].copy()
    event_windows = event_prepared["windows"].copy()
    model_windows["session_id"] = model_windows["session_id"].astype(str)
    event_windows["session_id"] = event_windows["session_id"].astype(str)
    model_windows["window"] = pd.to_numeric(model_windows["window"], errors="raise").astype(int)
    event_windows["window"] = pd.to_numeric(event_windows["window"], errors="raise").astype(int)

    if model_windows.duplicated(keys).any():
        raise ValueError("Window CSV contains duplicate (session_id, window) rows.")
    if event_windows.duplicated(keys).any():
        raise ValueError("Event CSV produces duplicate (session_id, window) rows.")

    model_keys = set(map(tuple, model_windows[keys].to_numpy()))
    event_keys = set(map(tuple, event_windows[keys].to_numpy()))
    if model_keys != event_keys:
        missing_from_windows = len(event_keys - model_keys)
        missing_from_events = len(model_keys - event_keys)
        raise ValueError(
            "The event CSV and window CSV do not describe the same windows. "
            f"Missing from window CSV: {missing_from_windows}; missing from event-derived windows: {missing_from_events}. "
            "Generate both files in the same script run and upload that pair."
        )

    # Check that the uploaded model features are exactly those extracted from
    # the paired events using the shared training-time feature extractor.
    compare = model_windows[[*keys, "delay_s", *features]].merge(
        event_windows[[*keys, "delay_s", *features]],
        on=keys,
        how="inner",
        validate="one_to_one",
        suffixes=("_uploaded", "_from_events"),
        sort=False,
    )
    for column in ["delay_s", *features]:
        left = pd.to_numeric(compare[f"{column}_uploaded"], errors="coerce").to_numpy(dtype=float)
        right = pd.to_numeric(compare[f"{column}_from_events"], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(left).all() or not np.isfinite(right).all():
            raise ValueError(f"Non-finite values found in paired column '{column}'.")
        if not np.allclose(left, right, rtol=1e-9, atol=1e-9):
            raise ValueError(
                f"Uploaded window feature '{column}' does not match the paired event CSV. "
                "Do not mix files from different generator runs."
            )

    # Attach the exact wall-clock window boundaries derived from event activity.
    timing = event_windows[[*keys, "window_start_epoch", "window_end_epoch"]]
    model_windows = model_windows.drop(
        columns=["window_start_epoch", "window_end_epoch"], errors="ignore"
    ).merge(timing, on=keys, how="left", validate="one_to_one", sort=False)
    if model_windows[["window_start_epoch", "window_end_epoch"]].isna().any().any():
        raise ValueError("Some windows could not be mapped to event timestamps.")

    result = {
        "input_type": "paired-event+feature-windows",
        "windows": model_windows,
        "raw_events": event_prepared["raw_events"],
        "has_truth": False,
        "truth": None,
        "features": list(features),
        "pair_validated": True,
    }
    if ground_truth_df is not None:
        return attach_ground_truth(result, ground_truth_df)
    return result


def attach_ground_truth(prepared: dict[str, Any], ground_truth_df: pd.DataFrame) -> dict[str, Any]:
    """Attach optional evaluation labels to a previously scored blind pair."""
    if prepared.get("input_type") != "paired-event+feature-windows":
        raise ValueError("Ground truth can only be attached to a validated event/window pair.")
    gt = ground_truth_df.copy()
    gt.columns = [str(c).strip() for c in gt.columns]
    keys = ["session_id", "window"]
    if not set([*keys, "label"]).issubset(gt.columns):
        raise ValueError("Ground-truth CSV must contain session_id, window, and label.")
    gt["session_id"] = gt["session_id"].astype(str)
    gt["window"] = pd.to_numeric(gt["window"], errors="raise").astype(int)
    gt["label"] = pd.to_numeric(gt["label"], errors="raise").astype(int)
    if not gt["label"].isin([0, 1]).all():
        raise ValueError("Ground-truth label must contain only 0 or 1.")
    if gt.duplicated(keys).any():
        raise ValueError("Ground-truth CSV contains duplicate (session_id, window) rows.")

    windows = prepared["windows"]
    joined = windows[keys].merge(
        gt[[*keys, "label"]], on=keys, how="left", validate="one_to_one", sort=False
    )
    if joined["label"].isna().any() or len(joined) != len(windows) or len(gt) != len(windows):
        raise ValueError("Ground-truth CSV must contain exactly one label for every uploaded window.")

    if "scenario" in gt.columns:
        scenario_counts = gt.groupby("session_id")["scenario"].nunique(dropna=False)
        if (scenario_counts > 1).any():
            raise ValueError("Ground-truth scenario must be consistent within each session.")
        gt_scenario = gt["scenario"].fillna("").astype(str).str.strip()
        if gt_scenario.eq("").any():
            raise ValueError("Ground-truth scenario values cannot be blank.")
        expected_label = gt_scenario.eq("mass_modification").astype(int).to_numpy()
        if not np.array_equal(expected_label, gt["label"].to_numpy(dtype=int)):
            raise ValueError("Ground-truth label does not match the project's scenario definition.")

    updated = dict(prepared)
    updated["has_truth"] = True
    updated["truth"] = joined["label"].to_numpy(dtype=int)
    return updated

def run_model_inference(prepared: dict[str, Any], bundle: dict[str, Any]) -> pd.DataFrame:
    """Score all bundled models with their saved thresholds; do not refit."""
    windows = prepared["windows"].copy()
    features = list(bundle["features"])
    X = windows[features].apply(pd.to_numeric, errors="raise")
    if X.isna().any().any() or not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Model features contain missing or non-finite values.")

    scored = windows.copy()
    for name, model in bundle["models"].items():
        probabilities = model.predict_proba(X)[:, 1]
        threshold = float(bundle["thresholds"][name])
        slug = name.lower().replace(" ", "_")
        scored[f"{slug}_score"] = probabilities
        scored[f"{slug}_threshold"] = threshold
        scored[f"{slug}_prediction"] = (probabilities >= threshold).astype(int)
    return scored


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[int, int, int, int]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return int(tn), int(fp), int(fn), int(tp)


def confusion_matrix_html(matrices: dict[str, tuple[int, int, int, int]]) -> str:
    """Render confusion matrices using literal integer strings only."""
    cards = []
    for name, (tn, fp, fn, tp) in matrices.items():
        cards.append(
            "<section class='rw-cm-card'>"
            f"<h4>{html.escape(str(name))}</h4>"
            "<table class='rw-cm'><thead><tr><th></th><th>Predicted benign</th>"
            "<th>Predicted attack</th></tr></thead><tbody>"
            f"<tr><th>Actual benign</th><td>{tn}</td><td>{fp}</td></tr>"
            f"<tr><th>Actual attack</th><td>{fn}</td><td>{tp}</td></tr>"
            "</tbody></table></section>"
        )
    if not cards:
        return ""
    return (
        "<style>.rw-cm-grid{display:flex;flex-wrap:wrap;gap:14px;margin:8px 0 16px}"
        ".rw-cm-card{border:1px solid #d7dce2;border-radius:8px;padding:12px;min-width:270px;flex:1}"
        ".rw-cm-card h4{margin:0 0 9px;font-size:14px}"
        ".rw-cm{border-collapse:collapse;width:100%;font-size:13px}"
        ".rw-cm th,.rw-cm td{border:1px solid #d7dce2;padding:8px;text-align:center}"
        ".rw-cm thead th,.rw-cm tbody th{background:#f3f5f7;font-weight:600}"
        ".rw-cm td{font-weight:700;font-variant-numeric:tabular-nums}</style>"
        "<div class='rw-cm-grid'>" + "".join(cards) + "</div>"
    )


def _format_utc(epoch: float | int | None) -> str:
    if epoch is None or pd.isna(epoch):
        return "Timestamp unavailable"
    value = pd.to_datetime(float(epoch), unit="s", utc=True)
    return value.isoformat(timespec="milliseconds").replace("+00:00", " UTC")


def _split_into_confirmed_runs(group: pd.DataFrame, prediction_col: str, min_run: int):
    ordered = group.sort_values("window")
    current = []
    previous = None
    for _, row in ordered.iterrows():
        window_number = int(row["window"])
        positive = int(row[prediction_col]) == 1
        if positive:
            if current and previous is not None and window_number == previous + 1:
                current.append(row)
            else:
                if len(current) >= min_run:
                    yield pd.DataFrame(current)
                current = [row]
        else:
            if len(current) >= min_run:
                yield pd.DataFrame(current)
            current = []
        previous = window_number
    if len(current) >= min_run:
        yield pd.DataFrame(current)


def _path_suffix(value: str) -> str:
    normalized = str(value).replace("\\", "/")
    return PurePosixPath(normalized).suffix.lower()


def _episode_behavior(episode: pd.DataFrame, raw_events: pd.DataFrame | None,
                      event_slice: pd.DataFrame | None) -> str:
    if event_slice is not None and not event_slice.empty:
        ev = event_slice.drop_duplicates(
            subset=[c for c in ["timestamp", "event_type", "path", "src_path"] if c in event_slice.columns]
        )
        counts = ev["event_type"].value_counts().to_dict()
        modified = int(counts.get("modified", 0))
        created = int(counts.get("created", 0))
        renamed = int(counts.get("moved", 0))
        extension_changes = 0
        if renamed:
            moves = ev[ev["event_type"].eq("moved")]
            extension_changes = int(sum(
                _path_suffix(r.path) != _path_suffix(r.src_path)
                for r in moves.itertuples(index=False)
            ))
        touched_files = int(ev.loc[ev["path"].astype(str).str.len() > 0, "path"].nunique())
    else:
        # Feature-only CSV: overlapping windows must not be summed (double counts).
        modified = int(episode["modified"].max()) if "modified" in episode else 0
        created = int(episode["created"].max()) if "created" in episode else 0
        renamed = int(episode["renamed"].max()) if "renamed" in episode else 0
        extension_changes = int(episode["extension_changes"].max()) if "extension_changes" in episode else 0
        touched_files = int(episode["files_20s"].max()) if "files_20s" in episode else (
            int(episode["unique_files"].max()) if "unique_files" in episode else 0
        )

    peak_rate = float(episode["modified_per_s"].max()) if "modified_per_s" in episode else 0.0
    sustained = int(episode["sustained_seconds"].max()) if "sustained_seconds" in episode else 0
    parts = []
    if modified:
        parts.append(f"{modified} modified")
    if created:
        parts.append(f"{created} created")
    if renamed:
        parts.append(f"{renamed} renamed")
    if extension_changes:
        parts.append(f"{extension_changes} extension changes")
    if touched_files:
        parts.append(f"{touched_files} files touched")
    if peak_rate:
        parts.append(f"peak {peak_rate:.2f} modifications/s")
    if sustained:
        parts.append(f"sustained {sustained}s")
    return "; ".join(parts) if parts else "Model threshold exceeded; event details unavailable."


def build_alert_table(scored: pd.DataFrame, bundle: dict[str, Any], selected_model: str,
                      raw_events: pd.DataFrame | None = None,
                      confirm_windows: int = CONFIRM_WINDOWS) -> tuple[pd.DataFrame, int]:
    """Map confirmed alert runs to suspect files and exact UTC windows.

    A confirmed episode requires two adjacent positive one-second windows,
    preserving the current notebook's two-window alert confirmation rule.
    """
    slug = selected_model.lower().replace(" ", "_")
    prediction_col = f"{slug}_prediction"
    score_col = f"{slug}_score"
    threshold = float(bundle["thresholds"][selected_model])
    rows: list[dict[str, Any]] = []
    episode_count = 0

    for session_id, group in scored.groupby("session_id", sort=False):
        for episode_number, episode in enumerate(
            _split_into_confirmed_runs(group, prediction_col, confirm_windows), start=1
        ):
            episode_count += 1
            first = episode.iloc[0]
            last = episode.iloc[-1]
            start_epoch = float(first["window_start_epoch"]) if pd.notna(first.get("window_start_epoch")) else np.nan
            end_epoch = float(last["window_end_epoch"]) if pd.notna(last.get("window_end_epoch")) else np.nan

            event_slice = None
            if raw_events is not None and pd.notna(start_epoch) and pd.notna(end_epoch):
                event_slice = raw_events[
                    raw_events["session_id"].astype(str).eq(str(session_id))
                    & (raw_events["timestamp"] > start_epoch)
                    & (raw_events["timestamp"] <= end_epoch)
                ].copy()
                event_slice = event_slice.drop_duplicates(
                    subset=[c for c in ["timestamp", "event_type", "path", "src_path"] if c in event_slice.columns]
                )

            activity_window = f"{_format_utc(start_epoch)} — {_format_utc(end_epoch)}"
            episode_score = float(episode[score_col].max())
            behavior = _episode_behavior(episode, raw_events, event_slice)
            decision = f"{selected_model} score {episode_score:.3f} ≥ threshold {threshold:.3f}"
            common_evidence = f"{decision}; {behavior}."

            if event_slice is not None and not event_slice.empty:
                file_frame = event_slice.copy()
                file_frame["path"] = file_frame["path"].fillna("").astype(str)
                file_frame = file_frame[file_frame["path"].str.strip().ne("")]
                if file_frame.empty:
                    file_entries = []
                else:
                    file_entries = []
                    for path, file_events in file_frame.groupby("path", sort=False):
                        action_counts = file_events["event_type"].value_counts().to_dict()
                        action_parts = []
                        for event_type in ["modified", "created", "moved"]:
                            count = int(action_counts.get(event_type, 0))
                            if count:
                                label = "renamed" if event_type == "moved" else event_type
                                action_parts.append(f"{label} ×{count}")
                        rename_sources = sorted(set(
                            x for x in file_events.loc[file_events["event_type"].eq("moved"), "src_path"].astype(str)
                            if x and x.lower() != "nan"
                        ))
                        details = "; ".join(action_parts) if action_parts else "file activity observed"
                        if rename_sources:
                            details += "; from " + ", ".join(rename_sources[:2])
                        observed_start = _format_utc(float(file_events["timestamp"].min()))
                        observed_end = _format_utc(float(file_events["timestamp"].max()))
                        file_entries.append((str(path), f"{details}; {common_evidence}", f"{observed_start} — {observed_end}"))

                if not file_entries:
                    file_entries = [("File path unavailable in this event window", common_evidence, activity_window)]
            else:
                # A feature-window CSV cannot recreate file-level provenance.
                path_col = next((c for c in ["suspect_file", "path"] if c in episode.columns), None)
                candidates = []
                if path_col:
                    candidates = sorted(set(episode[path_col].dropna().astype(str)))
                if not candidates:
                    candidates = ["File path unavailable in feature-window CSV"]
                if pd.notna(start_epoch) and pd.notna(end_epoch):
                    observed_window = activity_window
                else:
                    first_window = int(first["window"])
                    last_window = int(last["window"])
                    observed_window = f"Relative window {first_window}–{last_window}; absolute timestamp not supplied"
                file_entries = [(p, common_evidence, observed_window) for p in candidates]

            for path, evidence, observed_utc in file_entries:
                rows.append({
                    "session_id": str(session_id),
                    "alert_episode": f"{session_id}-A{episode_number:02d}",
                    "suspect_file": path,
                    "activity_window_utc": activity_window,
                    "file_observed_utc": observed_utc,
                    "evidence": evidence,
                })

    columns = ["session_id", "alert_episode", "suspect_file", "activity_window_utc", "file_observed_utc", "evidence"]
    alerts = pd.DataFrame(rows, columns=columns)
    if not alerts.empty:
        alerts = alerts.sort_values(["activity_window_utc", "session_id", "suspect_file"], kind="stable").reset_index(drop=True)
    return alerts, episode_count


def confusion_matrices_for_models(scored: pd.DataFrame, y_true: np.ndarray,
                                  bundle: dict[str, Any]) -> dict[str, tuple[int, int, int, int]]:
    matrices = {}
    y_true = np.asarray(y_true, dtype=int)
    for name in bundle["models"]:
        slug = name.lower().replace(" ", "_")
        matrices[name] = confusion_counts(y_true, scored[f"{slug}_prediction"].to_numpy(dtype=int))
    return matrices


def html_table(df: pd.DataFrame) -> str:
    """Small, readable HTML table for notebook display."""
    if df.empty:
        return "<p>No confirmed alerts for this model.</p>"
    return (
        "<style>.rw-table{border-collapse:collapse;width:100%;font-size:12px}"
        ".rw-table th,.rw-table td{border:1px solid #d7dce2;padding:7px 9px;text-align:left;vertical-align:top}"
        ".rw-table th{background:#f3f5f7;font-weight:650}"
        ".rw-table td{white-space:normal;word-break:break-word}"
        ".rw-table thead th{position:sticky;top:0;z-index:1}"
        ".rw-table tr:nth-child(even){background:#fafbfc}</style>"
        "<div style='max-height:520px;overflow:auto;border:1px solid #d7dce2;border-radius:8px'>"
        + df.to_html(index=False, escape=True, border=0, classes="rw-table")
        + "</div>"
    )


def alert_count_html(count: int, model_name: str) -> str:
    return (
        "<div style='border:1px solid #d7dce2;border-radius:8px;padding:12px 14px;display:inline-block;min-width:220px'>"
        "<div style='font-size:12px;color:#5b6570'>Total alerts triggered</div>"
        f"<div style='font-size:30px;font-weight:700;line-height:1.2'>{int(count)}</div>"
        f"<div style='font-size:12px;color:#5b6570'>{html.escape(model_name)} · {CONFIRM_WINDOWS} consecutive windows</div>"
        "</div>"
    )
