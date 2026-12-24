"""Export self-contained HTML/SVG presentation charts without Matplotlib.

Run from the project root:
    python scripts/export_presentation_figures.py

Every output is a standalone HTML file with inline SVG and CSS. No charting
package, external CDN, browser-side JavaScript, or network access is required.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import sys
from sklearn.metrics import confusion_matrix, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ransomwatch_runtime import FEATURES
from ransomwatch_html import (
    save_html_figure, vertical_bar_chart, grouped_bar_chart,
    horizontal_bar_chart, heatmap_chart, boxplot_grid,
    confusion_matrix_cards,
)

DATA = ROOT / "data"
OUT = ROOT / "artifacts"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

windows = pd.read_csv(DATA / "windows.csv")
events = pd.read_csv(DATA / "events.csv")
cv = pd.read_csv(OUT / "cross_validation_summary.csv")
metrics = pd.read_csv(OUT / "test_metrics.csv")
bundle = joblib.load(OUT / "model_bundle.joblib")
models = bundle["models"]

# 1 — Class balance at window and session levels.
class_names = {0: "Benign (0)", 1: "Mass modification (1)"}
wc = windows.label.value_counts().reindex([0, 1], fill_value=0)
sc = windows[["session_id", "label"]].drop_duplicates().label.value_counts().reindex([0, 1], fill_value=0)
window_html = vertical_bar_chart(
    "Window class balance", [class_names[i] for i in [0, 1]], wc.tolist(),
    value_labels=[f"{int(wc[i]):,}\n{100*wc[i]/max(int(wc.sum()),1):.2f}%" for i in [0, 1]],
    y_label="Number of windows", y_max=max(1, int(wc.max())*1.25), decimals=0,
    subtitle=f"{int(wc.sum()):,} rolling windows; class balance at model-input level.",
)
session_html = vertical_bar_chart(
    "Session class balance", [class_names[i] for i in [0, 1]], sc.tolist(),
    value_labels=[f"{int(sc[i]):,}\n{100*sc[i]/max(int(sc.sum()),1):.2f}%" for i in [0, 1]],
    y_label="Number of sessions", y_max=max(1, int(sc.max())*1.25), decimals=0,
    subtitle=f"{int(sc.sum()):,} sessions; split and cross-validation groups are session-based.",
)
save_html_figure(FIG, "eda_01_class_balance", "<div class='rw-grid'>"+window_html+session_html+"</div>", "RansomWatch class balance")

# 2 — Event composition by scenario.
event_types = ["created", "modified", "moved"]
event_counts = pd.crosstab(events.scenario, events.event_type).reindex(columns=event_types, fill_value=0)
event_counts = event_counts.loc[event_counts.sum(axis=1).sort_values(ascending=False).index]
event_pct = event_counts.div(event_counts.sum(axis=1), axis=0).fillna(0)*100
row_labels = [f"{name} (N={int(event_counts.loc[name].sum()):,})" for name in event_counts.index]
html = heatmap_chart("Observed file actions by scenario", row_labels, event_types,
    event_pct.to_numpy(), event_counts.to_numpy(),
    subtitle="Each cell gives the within-scenario percentage and exact event count.")
save_html_figure(FIG,"eda_02_event_mix_by_scenario",html,"Event mix by scenario")

# 3 — Univariate separation diagnostic.
auc_rows=[]
for feature in FEATURES:
    auc=float(roc_auc_score(windows.label,windows[feature]))
    auc_rows.append({"feature":feature,"separation_auc":max(auc,1-auc),"direction":"higher" if auc>=.5 else "lower"})
auc=pd.DataFrame(auc_rows).sort_values("separation_auc",ascending=True)
html=horizontal_bar_chart("Individual feature separation",auc.feature.tolist(),auc.separation_auc.tolist(),
    value_labels=[f"{r.separation_auc:.4f} ({r.direction})" for r in auc.itertuples()],
    x_min=.45,x_max=1.05,
    subtitle="Univariate separation AUC = max(AUC, 1 − AUC); this is feature screening, not model performance.")
save_html_figure(FIG,"eda_03_univariate_feature_auc",html,"Univariate feature separation")

# 4 — Top four individual feature distributions.
top_features=auc.sort_values("separation_auc",ascending=False).head(4).feature.tolist()
box_rows=[]
for feature in top_features:
    box_rows.append({"feature":feature,
        "benign":windows.loc[windows.label==0,feature].to_numpy(),
        "attack":windows.loc[windows.label==1,feature].to_numpy(),
        "auc":float(auc.loc[auc.feature==feature,"separation_auc"].iloc[0])})
html=boxplot_grid("Top feature distributions by class",box_rows,
    subtitle="Four strongest univariate features, separated by the benign and simulated mass-modification classes.",
    note="Boxes show Q1–Q3, median and 1.5×IQR whiskers; exact medians are printed.")
save_html_figure(FIG,"eda_04_top_feature_distributions",html,"Top feature distributions")

# 5 — Grouped-CV average precision; baseline is train OOF.
order=["Baseline","Random Forest","XGBoost"]
vals=[]; errs=[]
for name in order:
    r=cv.loc[cv.model==name].iloc[0]
    vals.append(float(r.search_mean_cv_ap) if pd.notna(r.search_mean_cv_ap) else float(r.oof_average_precision))
    errs.append(float(r.search_std_cv_ap) if pd.notna(r.search_std_cv_ap) else 0.0)
html=vertical_bar_chart("Model comparison — grouped CV / train OOF",order,vals,
    value_labels=[f"{v:.6f}" for v in vals],error=errs,y_max=1.05,y_label="Average Precision",
    subtitle="RF/XGBoost: best four-fold session-grouped validation AP; baseline: train-only OOF AP.")
save_html_figure(FIG,"model_01_grouped_cv_average_precision",html,"Grouped CV average precision")

# 6 — Train/validation gap.
learned=["Random Forest","XGBoost"]
html=grouped_bar_chart("Train–validation AP comparison",learned,{
    "Mean train-fold AP":[float(cv.loc[cv.model==n,"mean_train_cv_ap"].iloc[0]) for n in learned],
    "Mean validation AP":[float(cv.loc[cv.model==n,"search_mean_cv_ap"].iloc[0]) for n in learned],
},y_max=1.05,y_label="Average Precision",
subtitle="A larger train-to-validation gap is a warning sign for overfitting.")
save_html_figure(FIG,"model_02_train_validation_gap",html,"Train validation AP gap")

# 7 — Independent held-out test metrics.
html=grouped_bar_chart("Independent held-out test metrics",order,{
    "Precision":metrics.set_index("model").reindex(order).precision.fillna(0).tolist(),
    "Recall":metrics.set_index("model").reindex(order).recall.fillna(0).tolist(),
    "F1":metrics.set_index("model").reindex(order).f1.fillna(0).tolist(),
},y_max=1.08,y_label="Score",
subtitle="One untouched held-out set of sessions. Exact values are printed above bars.")
save_html_figure(FIG,"model_03_test_metrics",html,"Held-out test metrics")

# 8 — Global feature importance (distinct measures; do not compare scales directly).
rf=pd.Series(models["Random Forest"].feature_importances_,index=FEATURES).sort_values(ascending=False)
xgb_raw=models["XGBoost"].get_booster().get_score(importance_type="gain")
xgb=pd.Series({f:float(xgb_raw.get(f,0.0)) for f in FEATURES})
if xgb.sum()>0: xgb=(xgb/xgb.sum()).sort_values(ascending=False)
rf_html=horizontal_bar_chart("Random Forest — impurity importance",rf.head(10).index.tolist(),rf.head(10).values.tolist(),
    value_labels=[f"{v:.4f}" for v in rf.head(10).values],x_max=float(rf.head(10).max())*1.22,
    subtitle="Top ten global impurity importances.")
xgb_html=horizontal_bar_chart("XGBoost — normalized gain",xgb.head(10).index.tolist(),xgb.head(10).values.tolist(),
    value_labels=[f"{v:.4f}" for v in xgb.head(10).values],x_max=max(float(xgb.head(10).max())*1.22,.01),
    subtitle="Top ten gain values, normalized to sum to one.")
save_html_figure(FIG,"model_04_global_feature_importance","<div class='rw-grid'>"+rf_html+xgb_html+"</div>","Global feature importance")

# 9 — Confusion matrices from the held-out prediction CSV.
pred_path=OUT/"test_predictions_all_models.csv"
pred=pd.read_csv(pred_path)
matrices={}
for name,column in [("Baseline","baseline_prediction"),("Random Forest","random_forest_prediction"),("XGBoost","xgboost_prediction")]:
    tn,fp,fn,tp=confusion_matrix(pred.label.astype(int),pred[column].astype(int),labels=[0,1]).ravel()
    matrices[name]=[[int(tn),int(fp)],[int(fn),int(tp)]]
html=confusion_matrix_cards("Confusion matrices — exact window counts",matrices,
    subtitle="Rows are ground truth; columns are predictions. Counts are exact, with percentages of the complete test set.")
save_html_figure(FIG,"inference_01_confusion_matrices",html,"Held-out confusion matrices")

# 10 — Same global explanation measures in inference folder for the demo notebook.
save_html_figure(FIG,"inference_02_feature_importance","<div class='rw-grid'>"+rf_html+xgb_html+"</div>","Inference feature importance")

# Remove legacy image exports. The project intentionally keeps HTML-only charts.
for old in list(FIG.glob("*.png"))+list(FIG.glob("*.svg")):
    old.unlink()

descriptions = {
    "eda_01_class_balance.html": "Target balance at window and independent-session levels.",
    "eda_02_event_mix_by_scenario.html": "Exact event counts and within-scenario percentages.",
    "eda_03_univariate_feature_auc.html": "Single-feature separation ranking with direction.",
    "eda_04_top_feature_distributions.html": "Box plots and exact class medians for the strongest features.",
    "model_01_grouped_cv_average_precision.html": "Session-grouped validation AP, baseline OOF AP, and fold spread.",
    "model_02_train_validation_gap.html": "Bias–variance diagnostic using train and validation AP.",
    "model_03_test_metrics.html": "Precision, recall, and F1 on held-out sessions.",
    "model_04_global_feature_importance.html": "Global Random Forest impurity and XGBoost gain importance.",
    "inference_01_confusion_matrices.html": "Exact TN, FP, FN, and TP counts for all three models.",
    "inference_02_feature_importance.html": "Feature-importance view used in the inference demo.",
}
html_files=sorted(path for path in FIG.glob("*.html") if path.name != "index.html")
items=[]
for path in html_files:
    if path.name == "index.html":
        continue
    caption=descriptions.get(path.name,"RansomWatch chart export.")
    items.append(f"<article><h2><a href='{path.name}'>{path.stem.replace('_',' ')}</a></h2><p>{caption}</p></article>")
gallery="""<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>RansomWatch figure gallery</title><style>body{font-family:Arial,sans-serif;background:#f4f6f9;color:#202733;margin:0;padding:30px}main{max-width:1000px;margin:auto}h1{margin:0 0 8px}p.lead{color:#596579;margin:0 0 24px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px}article{background:white;border:1px solid #dce2ea;border-radius:10px;padding:18px;box-shadow:0 2px 8px #1b2a3a0c}h2{font-size:16px;text-transform:capitalize;margin:0 0 8px}a{color:#315f91;text-decoration:none}a:hover{text-decoration:underline}article p{font-size:13px;line-height:1.5;color:#596579;margin:0}</style></head><body><main><h1>RansomWatch — presentation figures</h1><p class='lead'>Standalone HTML/SVG charts. Open any chart in a browser; no external libraries or internet connection are required.</p><div class='grid'>"""+"".join(items)+"</div></main></body></html>"""
(FIG/"index.html").write_text(gallery,encoding="utf-8")
print(f"Exported {len(html_files)} self-contained HTML charts to {FIG}")
print(" - index.html (figure gallery)")
for path in html_files:
    print(" -",path.name)
