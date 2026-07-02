

import os
import json
import time
import random
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import networkx as nx
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split

try:
    from imblearn.over_sampling import SMOTE
    _SMOTE_AVAILABLE = True
except ImportError:
    _SMOTE_AVAILABLE = False

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from backend.anomaly_injection import inject_anomalies
from backend.features import fast_features, build_feature_matrix
from backend.model import build_pyg_data, train_gnn
from backend.evaluation import build_ensemble
from backend.visualization import (
    plot_full_dashboard,
    plot_training_loss,
    plot_roc_curves,
    plot_pr_curve,
    plot_confusion_matrix,
    plot_score_distribution,
    plot_method_auc_comparison,
    plot_degree_vs_score,
    plot_graph_visualization,
)

SEED = 42
OUTPUT_DIR = "results"


def _seed_everything():
    random.seed(SEED)
    np.random.seed(SEED)
    try:
        import torch
        torch.manual_seed(SEED)
    except ImportError:
        pass


def run_pipeline(dataset_path, output_dir=OUTPUT_DIR, progress_callback=None):
    
    _seed_everything()
    os.makedirs(output_dir, exist_ok=True)
    t_start = time.time()

    def _progress(stage, pct):
        if progress_callback:
            progress_callback(stage, pct)

    
    _progress("Loading graph…", 0.05)
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}\n"
            "Download from: https://snap.stanford.edu/data/ego-Facebook.html\n"
            "and place facebook_combined.txt inside the data/ folder."
        )

    G_clean = nx.read_edgelist(dataset_path, nodetype=int)
    G_clean = nx.convert_node_labels_to_integers(G_clean)
    N_orig = G_clean.number_of_nodes()
    E_orig = G_clean.number_of_edges()

    _progress("Computing pre-injection features…", 0.12)
    feats_before = fast_features(G_clean)

   
    _progress("Injecting synthetic anomalies…", 0.20)
    G, labels, anomaly_set = inject_anomalies(G_clean)
    N = G.number_of_nodes()
    n_anom = int(labels.sum())
    n_norm = int((labels == 0).sum())

  
    _progress("Engineering features (16-dim)…", 0.28)
    feat_norm, scaler = build_feature_matrix(G_clean, G)
    F_DIM = feat_norm.shape[1]

    _progress("Building graph data structure…", 0.33)
    data_pyg = build_pyg_data(G, feat_norm)

   
    _progress("Training GNN (GraphSAGE + GAT)…", 0.38)

    gnn_epoch_logs = []

    def gnn_cb(epoch, total, loss, f1v):
        gnn_epoch_logs.append((epoch, loss, f1v))
        frac = 0.38 + (epoch / total) * 0.30
        _progress(f"GNN epoch {epoch}/{total} — loss={loss:.4f}", frac)

    gnn_prob_all, train_losses = train_gnn(
        feat_norm, labels, data_pyg, progress_callback=gnn_cb
    )


    _progress("Training Gradient Boosting…", 0.70)

    idx_tr, _ = train_test_split(
        np.arange(N), test_size=0.2, random_state=SEED, stratify=labels
    )
    X_res, y_res = feat_norm[idx_tr], labels[idx_tr]
    if _SMOTE_AVAILABLE:
        try:
            sm = SMOTE(random_state=SEED, k_neighbors=5)
            X_res, y_res = sm.fit_resample(X_res, y_res)
        except Exception:
            pass

    gbm = GradientBoostingClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        min_samples_leaf=5,
        random_state=SEED,
    )
    gbm.fit(X_res, y_res)
    gbm_prob_all = gbm.predict_proba(feat_norm)[:, 1]

    
    _progress("Building ensemble and evaluating…", 0.82)
    eval_results = build_ensemble(feat_norm, labels, gnn_prob_all, gbm_prob_all)

    m = eval_results["metrics"]
    ensemble_score = eval_results["ensemble_score"]
    y_pred = eval_results["y_pred"]
    best_thr = eval_results["best_thr"]
    method_aucs = eval_results["method_aucs"]
    pr_curve = eval_results["pr_curve"]
    df_out = eval_results["df_predictions"]

    runtime = time.time() - t_start

    _progress("Generating plots…", 0.87)

    figs = {}

    fig_dash = plot_full_dashboard(
        train_losses=train_losses,
        method_aucs=method_aucs,
        pr_curve=pr_curve,
        auc_pr=m["auc_pr"],
        best_rec=m["recall"],
        best_prec=m["precision"],
        ensemble_score=ensemble_score,
        labels=labels,
        best_thr=best_thr,
        n_norm=n_norm,
        n_anom=n_anom,
        tn=m["tn"], fp=m["fp"], fn=m["fn"], tp=m["tp"],
        metrics=m,
    )
    figs["dashboard"] = fig_dash

    figs["training_loss"]      = plot_training_loss(train_losses)
    figs["roc_curves"]         = plot_roc_curves(method_aucs, labels)
    figs["pr_curve"]           = plot_pr_curve(pr_curve, m["auc_pr"],
                                                m["recall"], m["precision"], m["f1"])
    figs["confusion_matrix"]   = plot_confusion_matrix(m["tn"], m["fp"], m["fn"], m["tp"])
    figs["score_distribution"] = plot_score_distribution(
                                    ensemble_score, labels, best_thr, n_norm, n_anom)
    figs["method_auc"]         = plot_method_auc_comparison(method_aucs)
    figs["degree_vs_score"]    = plot_degree_vs_score(G, ensemble_score, labels, best_thr)
    figs["graph_viz"]          = plot_graph_visualization(G, labels, y_pred)

    
    _progress("Saving results…", 0.93)

    plot_paths = {}
    for name, fig in figs.items():
        path = os.path.join(output_dir, f"{name}.png")
        fig.savefig(path, dpi=120, bbox_inches="tight", facecolor="#0D1117")
        plt.close(fig)
        plot_paths[name] = path

    
    metrics_to_save = {k: v for k, v in m.items()}
    metrics_to_save["runtime_seconds"] = runtime
    metrics_to_save["n_nodes"] = int(N)
    metrics_to_save["n_edges"] = int(G.number_of_edges())
    metrics_to_save["n_anomalies"] = int(n_anom)
    metrics_to_save["n_normal"] = int(n_norm)
    metrics_to_save["threshold"] = float(best_thr)
    metrics_to_save["method_aucs"] = {
        name: {"auc": info["auc"], "ap": info["ap"], "f1_95": info["f1_95"]}
        for name, info in method_aucs.items()
    }

    metrics_path = os.path.join(output_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics_to_save, f, indent=2)

    
    csv_path = os.path.join(output_dir, "predictions.csv")
    df_out.to_csv(csv_path, index=False)

   
    report = _build_report(
        N, G, n_anom, n_norm, m, method_aucs, runtime
    )
    report_path = os.path.join(output_dir, "improved_anomaly_report.txt")
    with open(report_path, "w") as f:
        f.write(report)

    _progress("Done!", 1.0)

    return {
        "metrics": m,
        "metrics_full": metrics_to_save,
        "labels": labels,
        "y_pred": y_pred,
        "ensemble_score": ensemble_score,
        "best_thr": best_thr,
        "train_losses": train_losses,
        "method_aucs": method_aucs,
        "pr_curve": pr_curve,
        "df_predictions": df_out,
        "plot_paths": plot_paths,
        "report": report,
        "n_nodes": N,
        "n_edges": G.number_of_edges(),
        "n_anom": n_anom,
        "n_norm": n_norm,
        "runtime": runtime,
        "G": G,
    }


def _build_report(N, G, n_anom, n_norm, m, method_aucs, runtime):
    sep = "=" * 65
    ratio = n_norm / n_anom if n_anom > 0 else 0
    lines = f"""
{sep}
  IMPROVED GRAPH ANOMALY DETECTION  —  FULL REPORT
  Facebook Social Network (SNAP) Dataset
{sep}

DATASET
  Nodes    : {N:,}   Edges : {G.number_of_edges():,}
  Anomalies: {n_anom} injected (5% of nodes)
  Normal   : {n_norm:,}  |  Class ratio: {ratio:.1f}:1

MODEL STACK
  1. Z-score           (statistical baseline)
  2. IQR               (statistical baseline)
  3. Isolation Forest  (unsupervised ML)
  4. GraphSAGE + GAT   (supervised GNN, Focal Loss, SMOTE)
  5. Gradient Boosting (supervised tabular, SMOTE)
  Ensemble weights: Z=5%, IQR=5%, IF=10%, GNN=30%, GBM=50%

CONFUSION MATRIX
                    Predicted Normal  Predicted Anomaly
  Actual Normal     TN = {m['tn']:>6,}            FP = {m['fp']:>4}
  Actual Anomaly    FN = {m['fn']:>6}             TP = {m['tp']:>4}

FINAL METRICS
  ROC-AUC    : {m['auc_roc']:.4f}
  PR-AUC     : {m['auc_pr']:.4f}
  Accuracy   : {m['accuracy']*100:.4f}%
  F1 Score   : {m['f1']:.4f}
  Precision  : {m['precision']:.4f}
  Recall     : {m['recall']:.4f}
  Specificity: {m['specificity']:.4f}
  Precision@K: {m['precision_k']:.4f}  (K={m['K']})

METHOD-WISE AUC
"""
    for name, info in method_aucs.items():
        lines += f"  {name:20s} AUC={info['auc']:.4f}  AP={info['ap']:.4f}  F1@95%={info['f1_95']:.4f}\n"

    lines += f"\nRuntime: {runtime:.1f}s\n{sep}\n"
    return lines
