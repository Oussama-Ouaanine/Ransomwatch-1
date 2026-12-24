"""Generate a fresh, session-independent RansomWatch demo dataset.

The script performs benign file operations and controlled mass-modification
simulation ONLY inside a newly-created project sandbox. It records real
filesystem metadata events with watchdog, then builds model windows with the
same ransomwatch_runtime.extract_windows() function used by training.

Outputs (in data/unseen_demo_<run_id>/):
  demo_events.csv       Blind event telemetry: timestamp, event type, paths, session ID.
  demo_windows.csv      Blind model input: session_id, window, delay_s + exact training features.
  demo_ground_truth.csv Separate evaluation answer key; never passed to predict_proba().
  manifest.json         Schema, counts, hashes, and session-independence evidence.

Run from any directory:
  python scripts/generate_unseen_demo.py
  python scripts/generate_unseen_demo.py --sessions-per-scenario 5
  python scripts/generate_unseen_demo.py --sessions-per-scenario 2 --seed 123
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import sys
import time
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ransomwatch_runtime import FEATURES, extract_windows  # noqa: E402

try:
    from watchdog.events import FileSystemEventHandler
    from watchdog.observers import Observer
except ImportError as exc:  # pragma: no cover - depends on local installation
    raise SystemExit(
        "watchdog is required. Activate the project environment and run: "
        "python -m pip install watchdog"
    ) from exc

SCENARIOS = ("normal", "copy", "compression", "backup", "mass_modification")
EXTENSIONS = (".txt", ".csv", ".docx", ".xlsx", ".pdf", ".jpg", ".log", ".md")
RAW_EVENT_COLUMNS = (
    "timestamp", "event_type", "path", "src_path", "session_id",
    "session_start", "activity_start",
)


class EventCollector(FileSystemEventHandler):
    """Collect file metadata only; never read file contents."""

    def __init__(self, watched_folder: Path):
        self.watched_folder = str(watched_folder)
        self.events: list[dict] = []

    def on_any_event(self, event):
        if event.is_directory or event.event_type not in {"created", "modified", "moved", "deleted"}:
            return
        src = os.fsdecode(event.src_path)
        dest = os.fsdecode(getattr(event, "dest_path", "") or "")
        self.events.append({
            "timestamp": time.time(),
            "event_type": event.event_type,
            "path": dest or src,
            "src_path": src,
        })

    def __enter__(self):
        self.observer = Observer()
        self.observer.schedule(self, self.watched_folder, recursive=True)
        self.observer.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.observer.stop()
        self.observer.join()
        # Give the observer thread a moment to flush its final queued events.
        time.sleep(0.15)


def _inside_sandbox(path: Path, sandbox_root: Path) -> Path:
    resolved = path.resolve()
    root = sandbox_root.resolve()
    if resolved == root or root not in resolved.parents:
        raise RuntimeError(f"Refusing to write outside the demo sandbox: {resolved}")
    return resolved


def _retry(operation, *args):
    last_error = None
    for _ in range(20):
        try:
            return operation(*args)
        except PermissionError as exc:
            last_error = exc
            time.sleep(0.05)
    if last_error:
        raise last_error


def _write_dummy(path: Path, size: int, sandbox_root: Path):
    safe_path = _inside_sandbox(path, sandbox_root)
    safe_path.parent.mkdir(parents=True, exist_ok=True)
    _retry(safe_path.write_bytes, os.urandom(size))


def _prepare_session(session_root: Path, scenario: str, rng: random.Random, sandbox_root: Path):
    """Create dummy files before monitoring, matching the training workflow."""
    source = session_root / "source"
    work = session_root / "work"
    _inside_sandbox(session_root, sandbox_root)
    source.mkdir(parents=True, exist_ok=False)
    work.mkdir(parents=True, exist_ok=False)

    count = rng.randint(60, 140)
    destination = source if scenario in {"copy", "compression", "backup"} else work
    for index in range(count):
        _write_dummy(
            destination / f"doc_{index:03d}{rng.choice(EXTENSIONS)}",
            rng.randint(500, 20_000),
            sandbox_root,
        )

    if scenario == "backup" and rng.random() < 0.5:
        available = list(source.iterdir())
        for file_path in rng.sample(available, min(30, len(available))):
            target = _inside_sandbox(work / file_path.name, sandbox_root)
            _retry(shutil.copy2, file_path, target)
    return source, work


def _act(scenario: str, source: Path, work: Path, rng: random.Random, sandbox_root: Path):
    """Execute the same five controlled scenario families used by training."""
    if scenario == "normal":
        end_at = time.time() + rng.uniform(12, 22)
        while time.time() < end_at:
            files = [p for p in work.iterdir() if p.is_file()]
            if not files:
                break
            choice = rng.random()
            if choice < 0.70:
                _write_dummy(rng.choice(files), rng.randint(500, 20_000), sandbox_root)
            elif choice < 0.82:
                _write_dummy(work / f"new_{time.time_ns()}{rng.choice(EXTENSIONS)}", 2_000, sandbox_root)
            elif choice < 0.90:
                original = rng.choice(files)
                destination = _inside_sandbox(original.with_name("v2_" + original.name), sandbox_root)
                _retry(os.replace, original, destination)
            else:
                sample_size = rng.randint(5, min(60, len(files)))
                for file_path in rng.sample(files, sample_size):
                    _write_dummy(file_path, 3_000, sandbox_root)
            time.sleep(rng.uniform(0.1, 1.2))

    elif scenario in {"copy", "backup"}:
        delay = rng.uniform(0.02, 0.2)
        for file_path in sorted(source.iterdir()):
            target = _inside_sandbox(work / file_path.name, sandbox_root)
            _retry(shutil.copy2, file_path, target)
            time.sleep(delay)

    elif scenario == "compression":
        files = sorted(source.iterdir())
        partitions = rng.randint(3, 12)
        for part in range(partitions):
            archive = _inside_sandbox(work / f"archive_{part}.zip", sandbox_root)
            with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zip_file:
                for file_path in files[part::partitions]:
                    zip_file.write(file_path, file_path.name)
                    time.sleep(rng.uniform(0.03, 0.15))

    elif scenario == "mass_modification":
        # This is a harmless simulation: overwrite dummy bytes and optionally
        # rename/copy dummy files. No encryption, ransom note, or deletion.
        delay = rng.uniform(0.015, 0.3)
        mode = rng.choice(("rename", "inplace", "copy"))
        for file_path in sorted(work.iterdir()):
            size = file_path.stat().st_size
            if mode == "copy":
                _write_dummy(file_path.with_name(file_path.name + ".locked"), size, sandbox_root)
            _write_dummy(file_path, size, sandbox_root)
            if mode == "rename":
                destination = _inside_sandbox(file_path.with_name(file_path.name + ".locked"), sandbox_root)
                _retry(os.replace, file_path, destination)
            time.sleep(delay)
    else:  # pragma: no cover - protected by fixed scenario list
        raise ValueError(f"Unknown scenario: {scenario}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _record_session(
    scenario: str,
    sequence: int,
    run_id: str,
    sandbox_root: Path,
    rng: random.Random,
) -> pd.DataFrame:
    session_id = f"demo_{run_id}_{scenario}_{sequence:03d}_{uuid.uuid4().hex[:8]}"
    session_root = sandbox_root / session_id
    source, work = _prepare_session(session_root, scenario, rng, sandbox_root)
    time.sleep(0.35)  # allow file creation to settle before monitoring

    try:
        with EventCollector(work) as collector:
            session_start = time.time()
            time.sleep(rng.uniform(0, 4))
            activity_start = time.time()
            _act(scenario, source, work, rng, sandbox_root)
            time.sleep(1)

        if not collector.events:
            raise RuntimeError(
                f"No filesystem events were captured for {session_id}. "
                "Check that watchdog can monitor the project sandbox."
            )
        frame = pd.DataFrame(collector.events)
        frame["session_id"] = session_id
        frame["scenario"] = scenario
        frame["session_start"] = session_start
        frame["activity_start"] = activity_start
        return frame
    finally:
        # Only remove the unique directory created by this script.
        safe_session_root = _inside_sandbox(session_root, sandbox_root)
        if safe_session_root.exists():
            shutil.rmtree(safe_session_root)


def generate_dataset(sessions_per_scenario: int = 3, seed: int | None = None) -> dict[str, Path | int | str]:
    if sessions_per_scenario < 1:
        raise ValueError("sessions_per_scenario must be at least 1")

    data_dir = ROOT / "data"
    artifacts_dir = ROOT / "artifacts"
    data_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    training_events_path = data_dir / "events.csv"
    if not training_events_path.exists():
        raise FileNotFoundError(
            "data/events.csv is required to verify that generated session IDs "
            "are separate from the training corpus."
        )
    bundle_path = artifacts_dir / "model_bundle.joblib"
    if not bundle_path.exists():
        raise FileNotFoundError(
            "artifacts/model_bundle.joblib is missing. Train the models first with 03_model_selection.ipynb."
        )

    # Read only the IDs for an explicit no-overlap assertion.
    training_ids = set(pd.read_csv(training_events_path, usecols=["session_id"])["session_id"].astype(str))
    import joblib
    bundle = joblib.load(bundle_path)
    model_features = list(bundle["features"])
    if model_features != FEATURES:
        raise RuntimeError(
            "The runtime extractor feature order differs from the saved model bundle. "
            "Refusing to generate an incompatible demo CSV."
        )

    actual_seed = int(seed if seed is not None else random.SystemRandom().randrange(1, 2**31 - 1))
    random_master = random.Random(actual_seed)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    output_dir = data_dir / f"unseen_demo_{run_id}"
    output_dir.mkdir(parents=True, exist_ok=False)
    sandbox_root = ROOT / "sandbox" / f"unseen_demo_{run_id}"
    sandbox_root.mkdir(parents=True, exist_ok=False)

    try:
        jobs = [(scenario, number) for number in range(1, sessions_per_scenario + 1) for scenario in SCENARIOS]
        random_master.shuffle(jobs)
        event_frames = []
        for job_number, (scenario, sequence) in enumerate(jobs, start=1):
            session_rng = random.Random(random_master.randrange(1, 2**31 - 1))
            print(f"Collecting session {job_number}/{len(jobs)}: {scenario}")
            event_frames.append(_record_session(scenario, sequence, run_id, sandbox_root, session_rng))

        labeled_events = pd.concat(event_frames, ignore_index=True)
        generated_ids = set(labeled_events["session_id"].astype(str))
        overlap = training_ids.intersection(generated_ids)
        if overlap:
            raise RuntimeError(f"Generated demo unexpectedly overlaps training IDs: {sorted(overlap)[:3]}")

        # Keep the scenario only in memory for feature extraction and the
        # separate answer key. The model-facing event/window CSVs stay blind.
        windows = extract_windows(labeled_events)
        if windows.empty:
            raise RuntimeError("The event-to-window extractor returned no windows.")
        if windows[model_features].isna().any().any():
            raise RuntimeError("Generated windows contain missing model features.")
        if not np.isfinite(windows[model_features].to_numpy(dtype=float)).all():
            raise RuntimeError("Generated windows contain non-finite model features.")

        # File/timestamp source for forensic mapping. No scenario or label.
        events_blind = labeled_events.loc[:, list(RAW_EVENT_COLUMNS)].copy()
        events_path = output_dir / "demo_events.csv"
        events_blind.to_csv(events_path, index=False, encoding="utf-8-sig")

        # Exact same 15 ordered model features as training, plus stable row keys
        # and relative window time. No label/scenario columns are included.
        windows_blind = windows[["session_id", "window", "delay_s", *model_features]].copy()
        windows_path = output_dir / "demo_windows.csv"
        windows_blind.to_csv(windows_path, index=False, encoding="utf-8-sig")

        # Ground truth is kept in a distinct file. It is used only after scoring.
        truth = windows[["session_id", "window", "scenario", "label"]].copy()
        truth_path = output_dir / "demo_ground_truth.csv"
        truth.to_csv(truth_path, index=False, encoding="utf-8-sig")

        # Validate one-to-one linkage and schema before declaring success.
        key_columns = ["session_id", "window"]
        if windows_blind.duplicated(key_columns).any() or truth.duplicated(key_columns).any():
            raise RuntimeError("Duplicate session_id/window keys detected.")
        if len(windows_blind) != len(truth):
            raise RuntimeError("Feature and ground-truth files have different row counts.")
        if set(windows_blind["session_id"].astype(str)) != set(events_blind["session_id"].astype(str)):
            raise RuntimeError("Event and feature files do not contain the same session IDs.")
        if {"label", "scenario"}.intersection(events_blind.columns):
            raise RuntimeError("Blind event telemetry unexpectedly contains ground truth.")
        if {"label", "scenario"}.intersection(windows_blind.columns):
            raise RuntimeError("Blind model input unexpectedly contains ground truth.")

        manifest = {
            "run_id": run_id,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "seed": actual_seed,
            "sessions_per_scenario": sessions_per_scenario,
            "training_sessions": len(training_ids),
            "generated_sessions": int(labeled_events["session_id"].nunique()),
            "session_id_overlap_with_training": int(len(overlap)),
            "event_rows": int(len(events_blind)),
            "window_rows": int(len(windows_blind)),
            "feature_columns_in_training_order": model_features,
            "model_input_columns": list(windows_blind.columns),
            "scenario_session_counts": {
                str(k): int(v)
                for k, v in labeled_events[["session_id", "scenario"]].drop_duplicates()["scenario"].value_counts().items()
            },
            "ground_truth_window_counts": {
                str(int(k)): int(v) for k, v in truth["label"].value_counts().sort_index().items()
            },
            "files": {
                events_path.name: _sha256(events_path),
                windows_path.name: _sha256(windows_path),
                truth_path.name: _sha256(truth_path),
            },
            "method": (
                "Fresh dummy-file activity was executed inside an isolated project sandbox and captured "
                "with watchdog. Window features were produced by the same ransomwatch_runtime.extract_windows "
                "function used by training. Model input has no label/scenario. Ground truth is a separate file."
            ),
            "safety": "Only dummy files inside this run's sandbox were created, modified, renamed, zipped, and removed.",
        }
        manifest_path = output_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        latest = artifacts_dir / "latest_unseen_demo.json"
        latest.write_text(json.dumps({
            "run_id": run_id,
            "output_dir": str(output_dir.relative_to(ROOT)),
            "events_csv": str(events_path.relative_to(ROOT)),
            "windows_csv": str(windows_path.relative_to(ROOT)),
            "ground_truth_csv": str(truth_path.relative_to(ROOT)),
            "manifest": str(manifest_path.relative_to(ROOT)),
        }, indent=2), encoding="utf-8")

        return {
            "output_dir": output_dir,
            "events_csv": events_path,
            "windows_csv": windows_path,
            "ground_truth_csv": truth_path,
            "manifest": manifest_path,
            "sessions": int(labeled_events["session_id"].nunique()),
            "events": int(len(events_blind)),
            "windows": int(len(windows_blind)),
            "overlap": int(len(overlap)),
            "seed": actual_seed,
        }
    finally:
        # Remove only this run's sandbox, never user folders.
        if sandbox_root.exists():
            safe_root = sandbox_root.resolve()
            expected_parent = (ROOT / "sandbox").resolve()
            if expected_parent in safe_root.parents:
                shutil.rmtree(safe_root)


def main():
    parser = argparse.ArgumentParser(description="Generate a fresh blind RansomWatch demo dataset.")
    parser.add_argument(
        "--sessions-per-scenario", type=int, default=3,
        help="Independent sessions for each of the five scenarios (default: 3).",
    )
    parser.add_argument("--seed", type=int, default=None, help="Optional seed to reproduce the activity variation.")
    args = parser.parse_args()
    result = generate_dataset(args.sessions_per_scenario, args.seed)

    print("\nUNSEEN DEMO DATASET CREATED")
    print(f"Output folder : {result['output_dir']}")
    print(f"Event CSV     : {result['events_csv']}")
    print(f"Window CSV    : {result['windows_csv']}")
    print(f"Ground truth  : {result['ground_truth_csv']}  (upload only after prediction, for evaluation)")
    print(f"Manifest      : {result['manifest']}")
    print(f"Sessions      : {result['sessions']}")
    print(f"Events        : {result['events']}")
    print(f"Model windows : {result['windows']}")
    print(f"Training ID overlap: {result['overlap']}")
    print(f"Seed          : {result['seed']}")
    print("\nUpload demo_events.csv + demo_windows.csv in notebook 04 / the web app.")
    print("Upload demo_ground_truth.csv only when you want to show evaluation matrices.")


if __name__ == "__main__":
    main()
