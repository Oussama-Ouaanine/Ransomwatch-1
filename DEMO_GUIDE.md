# RansomWatch — fresh unseen-data demo

## Correct test-data design

A valid live demo must use **new sessions and new feature values**, but the classifier input must have the exact same feature schema and extraction process used for training.

This project creates three linked CSVs in one run:

| File | Purpose | Used by the classifier? |
|---|---|---:|
| `demo_events.csv` | Event provenance: timestamps, event types, file paths, session IDs | No — forensic mapping only |
| `demo_windows.csv` | `session_id`, `window`, `delay_s`, and the exact 15 ordered training features | **Yes** |
| `demo_ground_truth.csv` | Separate `scenario` and `label` answer key | No — evaluation only, after predictions |

The model receives only the feature columns from `demo_windows.csv`. It never receives file paths, timestamps, scenario names, or labels. The event CSV is used to map confirmed model alerts back to the affected file names and original UTC event times. The ground-truth CSV is optional and is opened only after predictions have been saved.

## Step 1 — Generate a new dataset on your computer

Run this command from the `RansomWatch_Updated` project directory:

```bash
python scripts/generate_unseen_demo.py
```

The default creates 3 new sessions for each of the five project scenarios (15 sessions total). For a larger classroom sample, use:

```bash
python scripts/generate_unseen_demo.py --sessions-per-scenario 5
```

For a reproducible activity pattern, you may provide a seed:

```bash
python scripts/generate_unseen_demo.py --sessions-per-scenario 3 --seed 123
```

Without `--seed`, each run selects a fresh random seed and creates new session IDs.

The script performs controlled file operations using **dummy files inside a newly-created project sandbox**. Watchdog records the actual filesystem metadata events. The script then calls the same `ransomwatch_runtime.extract_windows()` function used by the training pipeline. It does not train, tune, or modify any model.

The five scenario families are the same ones represented in training: `normal`, `copy`, `compression`, `backup`, and `mass_modification`. The generated sessions and random values are new; the task families remain the same so the input distribution is comparable. This is an unseen-session test within a controlled simulator, not proof of detection on real ransomware or previously unknown attack families.

The script creates a new folder such as:

```text
data/unseen_demo_20261224_143000_a1b2c3/
    demo_events.csv
    demo_windows.csv
    demo_ground_truth.csv
    manifest.json
```

It also writes `artifacts/latest_unseen_demo.json` with the newest output paths. The manifest records the feature order, row/session counts, file hashes, and the zero-overlap check against `data/events.csv`.

## Step 2 — Run the interactive notebook demo

1. Install the project dependencies: `python -m pip install -r requirements.txt`.
2. Run `jupyter lab` from the project root.
3. Open `04_csv_inference_demo.ipynb` and run **Cell 1** to display the upload controls.
4. Upload `demo_events.csv` from the new run folder into **1 · Event CSV**.
5. Upload the matching `demo_windows.csv` from that exact same folder into **2 · Window CSV**.
6. Leave **3 · Ground truth** empty for a blind prediction-only run. For a classroom evaluation, upload `demo_ground_truth.csv` after the prediction step is complete.
7. Select the model used for the analyst alert table and click **Run inference and triage**.

The notebook validates the two files before inference. It checks that:

- both files contain the same session/window keys;
- the model feature columns exactly match the saved training feature order;
- feature values in the uploaded window CSV match values independently re-extracted from the paired event CSV;
- neither blind input file contains scenario or label columns.

A file pair from different generator runs is rejected. The models and saved thresholds are used as-is; the demo does not call `fit()` or `fit_transform()`.

## What the notebook displays

- One confusion matrix per model, with whole-number counts only, when the separate ground truth is uploaded.
- The number of confirmed alert episodes for the selected model.
- A file-level table with session, alert episode, suspect path, exact UTC activity window, exact observed file-event times, and concise behavioral evidence.

The alert rule remains **two adjacent positive one-second windows**. Consecutive positive windows are grouped into one alert episode instead of being presented as separate alerts. Predictions and the alert timeline are written under `artifacts/`.

## Step 3 — Use the web GUI

Run Cell 2 in the notebook or launch Streamlit from a terminal:

```bash
streamlit run app.py
```

Open `http://localhost:8501`. Upload the matching event and window CSVs. The ground-truth file is optional and is used only for evaluation after predictions.

## Why upload two input CSVs?

The **window file** is the proper model dataset: it has the exact same 15 columns used by training, but values from new sessions. The **event file** contains the raw provenance that aggregated features cannot retain: actual file paths and timestamps. The pipeline verifies that both files describe the same windows, then uses each file only for its intended purpose.

Do not upload an event CSV alone and assume it is the model's direct input. The classifier is trained on the 15 aggregated window features, not raw event strings or file paths.

## Interpretation limits

- The classifier detects patterns resembling the project's simulated mass-modification scenario; it does not inspect file contents or malware binaries.
- All file operations are limited to dummy files in the generated sandbox. The script does not encrypt, delete, or block user files.
- New sessions are independent of the training session IDs, but they use the same five controlled scenario families. This measures generalization to new runs of those scenarios, not generalization to unseen real-world ransomware families.
- A model score above threshold is a triage signal, not proof of ransomware. A human investigator must validate the activity and context.
- A confusion matrix is valid only when the separately generated ground truth matches the uploaded window dataset.
