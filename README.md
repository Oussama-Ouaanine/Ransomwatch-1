# RansomWatch — Behavioural File-Activity Detection

RansomWatch is a local laboratory project that converts file-system metadata events into short time windows, then classifies each window as **benign** or **simulated mass modification**. The primary demo is an interactive Jupyter CSV upload with analyst-ready alert timelines. A matching Streamlit interface is included as a secondary demo.

> **Scope and limitation:** the dataset is generated from controlled scenarios. The project does not detect ransomware binaries, inspect file contents, or prove detection of real ransomware families. High scores apply only to this synthetic laboratory corpus.

## Guide d'installation et de lancement (jury)

Les commandes ci-dessous doivent être exécutées depuis la racine du projet. Python 3.11 ou une version plus récente est requis.

### 1. Télécharger le projet et installer les dépendances

```bash
git clone https://github.com/Oussama-Ouaanine/Ransomwatch-1.git
cd Ransomwatch-1
python -m venv .venv
```

Activer l'environnement virtuel, puis installer les dépendances :

**Windows PowerShell**

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**Linux / macOS**

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 2. Générer les fichiers de démonstration et lancer l'application

Le modèle entraîné est déjà fourni dans `artifacts/model_bundle.joblib`. Générez un nouvel échantillon de démonstration, puis lancez l'interface :

```bash
python scripts/generate_unseen_demo.py
streamlit run app.py
```

Ouvrez `http://localhost:8501`, puis téléversez `demo_events.csv` et `demo_windows.csv` depuis le même dossier `data/unseen_demo_<run_id>/`. Le fichier `demo_ground_truth.csv` est facultatif et sert uniquement à afficher les résultats d'évaluation. Le générateur crée et surveille uniquement des fichiers factices dans son bac à sable local.

Pour utiliser le notebook interactif à la place de l'application web :

```bash
jupyter lab
```

Ouvrez `04_csv_inference_demo.ipynb` dans le navigateur et suivez les étapes de téléversement de la cellule 1. La cellule 2 peut aussi démarrer l'interface Streamlit.

### Scripts d'exécution

| Commande | Utilité |
|---|---|
| `python scripts/generate_unseen_demo.py` | Génère des sessions inédites et les trois CSV requis pour la démonstration. Ajouter `--sessions-per-scenario 5` pour augmenter l'échantillon. |
| `streamlit run app.py` | Démarre l'interface web de triage. |
| `jupyter lab` | Démarre JupyterLab pour exécuter les notebooks, notamment `04_csv_inference_demo.ipynb`. |
| `python scripts/prepare_test_csv.py` | Recrée le jeu de test séparé par session à partir de `data/windows.csv`. |
| `python scripts/export_presentation_figures.py` | Régénère les graphiques HTML à partir des données et résultats existants. |

Les dépendances Python sont regroupées dans [`requirements.txt`](requirements.txt). Le fichier comprend les bibliothèques de calcul et de machine learning, JupyterLab et ses widgets, Streamlit pour l'interface web, ainsi que Watchdog pour la collecte des événements du système de fichiers. Installez-les avec `python -m pip install -r requirements.txt`.


## Recommended classroom demonstration — generate a fresh event/window pair

Use `python scripts/generate_unseen_demo.py` before the presentation. The script creates new dummy-file activity inside a sandbox, captures event metadata with Watchdog, and derives model windows with the same `ransomwatch_runtime.extract_windows()` function used for training.

Each run creates a new `data/unseen_demo_<run_id>/` folder containing three linked files:

- `demo_events.csv`: blind event telemetry with file paths and exact timestamps. It is used only for forensic evidence mapping.
- `demo_windows.csv`: blind model input with `session_id`, `window`, `delay_s`, and the exact ordered 15 training features. This is what the classifier scores.
- `demo_ground_truth.csv`: separate scenario/label answer key, used only after predictions for confusion matrices.

The notebook and web app require the matching event and window CSVs from the same run. They validate that the window features exactly match a fresh extraction from the event CSV and reject mixed files. Ground truth is optional. This is a new-session test from the same controlled scenario families, not evidence of real-world ransomware detection. See [`DEMO_GUIDE.md`](DEMO_GUIDE.md) for the complete run sequence.

## What is included

```text
RansomWatch_Updated/
├── 00_common.ipynb                     # shared sandbox collector and scenarios
├── 01_collecte_donnees.ipynb            # optional event collection with Watchdog
├── 02_eda.ipynb                        # concise EDA; exports presentation figures
├── 03_model_selection.ipynb            # grouped CV tuning and model training
├── 04_csv_inference_demo.ipynb          # blind independent-CSV inference/evaluation workflow
├── app.py                              # minimal Streamlit SOC triage interface
├── ransomwatch_runtime.py              # shared event-to-feature extraction
├── ransomwatch_triage.py               # shared upload, inference, and file/timeline evidence
├── ransomwatch_html.py                 # dependency-free HTML/SVG chart renderer
├── requirements.txt
├── scripts/
│   ├── prepare_test_csv.py              # creates the original session-held-out split
│   ├── generate_unseen_demo.py          # creates fresh blind event/window/ground-truth CSVs
│   ├── prepare_fresh_demo_csv.py         # legacy converter for the archived demo sample
│   └── export_presentation_figures.py   # regenerates model charts from artifacts
├── generate_unseen_demo.bat             # Windows shortcut for fresh demo generation
├── data/
│   ├── events.csv                       # 520-session development event corpus
│   ├── windows.csv                      # 5-second windows, 1-second step
│   ├── test_windows.csv                 # original session-held-out research split
│   └── unseen_demo_<run_id>/             # new per-run event, window, answer-key CSVs + manifest
└── artifacts/
    ├── model_bundle.joblib
    ├── session_split.csv
    ├── selected_hyperparameters.json
    ├── random_forest_search_results.csv
    ├── xgboost_search_results.csv
    ├── cross_validation_summary.csv
    ├── test_metrics.csv
    ├── test_predictions_all_models.csv
    ├── latest_unseen_demo.json            # paths to the most recently generated demo CSVs
    ├── demo_unseen_manifest.json         # archived earlier demo sample evidence
    ├── demo_unseen_window_metrics.csv    # archived earlier sample metrics
    ├── demo_unseen_session_metrics.csv  # archived earlier sample metrics
    └── figures/                         # standalone HTML charts + index.html gallery
```

## Models: exactly three

| Model | Purpose | Decision logic |
|---|---|---|
| Baseline | Non-learning reference | `DummyClassifier(strategy="prior")`; assigns the training attack prior to every row |
| Random Forest | Tuned supervised model | 100 trees; depth 8; minimum leaf size 2; 70% feature sampling; balanced subsampling |
| XGBoost | Tuned boosted-tree comparison | 200 trees; depth 4; learning rate 0.05; row/column subsampling; split and L2 regularization |

The baseline is deliberately simple. In this corpus, its training attack prior is below 0.50, so a 0.50 threshold predicts every row as benign. That shows why a real feature-based model is required.

See [`MODEL_SELECTION_REPORT.md`](MODEL_SELECTION_REPORT.md) for the full hyperparameter rationale, candidate-search evidence, cross-validation results, and independent test metrics.

## Installation

Use Python 3.11 or newer. From the project root:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Linux/macOS:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The saved model bundle was created with the versions pinned in `requirements.txt`. For best compatibility, use that environment. If you change scikit-learn or XGBoost versions, rerun notebook 03 to rebuild the bundle.

## Primary method — paired CSV notebook demo

Generate the data first:

```bash
python scripts/generate_unseen_demo.py --sessions-per-scenario 3
```

For a larger sample, use `--sessions-per-scenario 5`. The script prints the exact output folder and file paths. Install the project dependencies with `python -m pip install -r requirements.txt`, then start `jupyter lab`. Open `04_csv_inference_demo.ipynb` and run its two main code cells.

### Cell 1 — Notebook test and evaluation

Upload two files from the **same generated run**:

1. `demo_events.csv` — file paths, raw event types, event timestamps, session IDs. Used only for evidence and timeline reconstruction.
2. `demo_windows.csv` — session/window identifiers, relative window time, and the exact ordered 15 training features. Used as the model input.

Optionally upload `demo_ground_truth.csv` as a third file after the predictions have been generated. It is used only to calculate the confusion matrices. Without it, predictions and forensic triage still run but no confusion matrix is shown.

Before inference, the notebook verifies that the event/window files match on every `(session_id, window)` key and that all model feature values match a new extraction from the uploaded events. It rejects mismatched files, changed feature order, labels in blind inputs, and missing values. The models are not retrained or retuned.

The classifier receives only the 15 numeric window features. The event CSV is used to map positive windows back to suspect file paths and precise UTC timestamps. The answer key is separate. This preserves the distinction between model input, forensic provenance, and evaluation labels.

The selected triage model reports confirmed alert episodes using the existing **two-adjacent-positive-window** rule. The table includes session ID, alert episode, suspect file, UTC activity interval, observed event timestamps, and concise behavioral evidence. Predictions and the alert timeline are exported under `artifacts/`.

### Cell 2 — Web GUI demo

The second code cell launches the standalone Streamlit interface at `http://localhost:8501`. It uses the same paired-file validation, model bundle, saved thresholds, optional ground-truth evaluation, and alert evidence table. Alternatively run `streamlit run app.py` from the project root.

## Presentation figures

All figures are exported to `artifacts/figures/` as standalone `.html` files. Each file contains inline SVG and CSS and can be opened directly in a browser. `index.html` provides a gallery of all charts.

**No Matplotlib, Seaborn, Plotly, or charting package is used.** The chart renderer is `ransomwatch_html.py`, which builds lightweight SVG markup using Python strings and the existing NumPy dependency. It produces a familiar scientific-plot style: axes, ticks, gridlines, bars, box plots, heatmaps, legends, and exact data labels. The same functions render in Jupyter and save HTML exports for presentation use.

The chart set covers class balance, scenario event mix, univariate feature separation, feature distributions, grouped-CV AP, train/validation gap, held-out metrics, confusion matrices, and global feature importance.

Each notebook chart is rendered inline by `show_html(...)`, which calls `IPython.display.display(IPython.display.HTML(...))`. The figure should appear directly beneath the code cell that calls it. Run that cell and expand the output area; `save_html_figure(...)` alone only writes the standalone HTML file.

To regenerate all EDA, model, and inference figures from the saved datasets/models/results:

```bash
python scripts/export_presentation_figures.py
```

## Methodology and interpretation

- Features are extracted from 5-second windows with a 1-second step.
- The target is `1` only for `mass_modification`; all other scenarios are labelled `0`.
- Random Forest and XGBoost use four-fold `StratifiedGroupKFold`, grouped by session.
- Hyperparameters are selected using mean validation Average Precision. The saved search CSVs contain per-fold validation/training scores for every sampled candidate.
- Each learned model's threshold is selected by maximizing F1 on train-only out-of-fold probabilities.
- The held-out test set is not used to tune parameters or thresholds.
- Random Forest impurity importance and XGBoost gain are global model summaries, not causal proof. The inference notebook also gives additive XGBoost contributions for individual rows.

## Safety note

The included file operations and simulated attack scenarios should remain restricted to the project's sandbox and dummy files. Do not point a live file watcher at personal folders or production data. The demo does not encrypt, delete, or block files.


## Windows / Anaconda: `WinError 0xc06d007f` in `threadpoolctl`

The model-selection notebook does not explicitly import or call `threadpoolctl.threadpool_limits()`. Random Forest, XGBoost, and the cross-validation search are configured with `n_jobs=1`; the notebook sets conservative BLAS/OpenMP thread environment variables before importing NumPy. After updating the notebook, **restart the Jupyter kernel** and run it from the first cell.

If the same MKL error occurs during a NumPy/scikit-learn operation even after removing the wrapper, the local Anaconda MKL installation may be inconsistent. In the `cybersec-lab` environment, repair the numerical runtime with:

```bash
conda activate cybersec-lab
conda install -y mkl intel-openmp mkl-service --force-reinstall
```

Then close and reopen Jupyter. Do not use `threadpool_limits()` as a workaround in this environment.
