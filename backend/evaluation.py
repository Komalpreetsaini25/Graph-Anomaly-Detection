

import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve,
)
from sklearn.ensemble import IsolationForest
from scipy.stats import zscore

SEED = 42
ANOMALY_RATE = 0.05


def zscore_method(X):
    return np.abs(zscore(X)).sum(axis=1)


def iqr_method(X):
    df = pd.DataFrame(X)
    Q1, Q3 = df.quantile(0.25), df.quantile(0.75)
    IQR = Q3 - Q1
    return ((df - Q1) / (IQR + 1e-9)).abs().sum(axis=1).values


def isolation_forest_method(X, contamination=ANOMALY_RATE, seed=SEED):
    ifo = IsolationForest(contamination=contamination, random_state=seed, n_jobs=-1)
    ifo.fit(X)
    return -ifo.decision_function(X)


def norm01(a):
    return (a - a.min()) / (a.max() - a.min() + 1e-9)


def build_ensemble(feat_norm, labels, gnn_prob_all, gbm_prob_all):
    
    z_scores = norm01(zscore_method(feat_norm))
    iqr_scores = norm01(iqr_method(feat_norm))
    if_scores = norm01(isolation_forest_method(feat_norm))
    score_gnn = norm01(gnn_prob_all)
    score_gbm = norm01(gbm_prob_all)

    ensemble_score = (
        0.05 * z_scores
        + 0.05 * iqr_scores
        + 0.10 * if_scores
        + 0.30 * score_gnn
        + 0.50 * score_gbm
    )

    
    p_all, r_all, th_all = precision_recall_curve(labels, ensemble_score)
    f1_all = 2 * p_all * r_all / (p_all + r_all + 1e-9)
    best_bi = np.argmax(f1_all)
    best_thr = float(th_all[best_bi]) if best_bi < len(th_all) else 0.5

    y_pred = (ensemble_score >= best_thr).astype(int)
    cm = confusion_matrix(labels, y_pred)
    tn, fp, fn, tp = cm.ravel()

    auc_roc = roc_auc_score(labels, ensemble_score)
    auc_pr = average_precision_score(labels, ensemble_score)
    acc = accuracy_score(labels, y_pred)
    prec = precision_score(labels, y_pred, zero_division=0)
    rec = recall_score(labels, y_pred, zero_division=0)
    f1 = f1_score(labels, y_pred, zero_division=0)
    spec = tn / (tn + fp + 1e-9)

    K = int(labels.sum())
    top_k = np.argsort(ensemble_score)[-K:]
    prec_k = labels[top_k].sum() / K

  
    fpr_e, tpr_e, _ = roc_curve(labels, ensemble_score)

    methods_dict = {
        "Z-score": z_scores,
        "IQR": iqr_scores,
        "IsoForest": if_scores,
        "GNN (SAGE+GAT)": score_gnn,
        "GradBoost": score_gbm,
        "Ensemble": ensemble_score,
    }
    method_aucs = {
        name: {
            "auc": roc_auc_score(labels, sc),
            "ap": average_precision_score(labels, sc),
            "f1_95": f1_score(
                labels,
                (sc >= np.percentile(sc, 95)).astype(int),
                zero_division=0,
            ),
            "fpr": roc_curve(labels, sc)[0].tolist(),
            "tpr": roc_curve(labels, sc)[1].tolist(),
            "scores": sc,
        }
        for name, sc in methods_dict.items()
    }

   
    N = len(labels)
    df_out = pd.DataFrame(
        {
            "Node": list(range(N)),
            "Z_Score": z_scores,
            "IQR_Score": iqr_scores,
            "IsoForest_Score": if_scores,
            "GNN_Score": score_gnn,
            "GradBoost_Score": score_gbm,
            "Ensemble_Score": ensemble_score,
            "True_Label": labels,
            "Predicted": y_pred,
        }
    )

    return {
        "ensemble_score": ensemble_score,
        "y_pred": y_pred,
        "best_thr": best_thr,
        "metrics": {
            "auc_roc": auc_roc,
            "auc_pr": auc_pr,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "specificity": spec,
            "precision_k": prec_k,
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "K": K,
        },
        "method_aucs": method_aucs,
        "pr_curve": {"precision": p_all.tolist(), "recall": r_all.tolist()},
        "roc_curve": {"fpr": fpr_e.tolist(), "tpr": tpr_e.tolist()},
        "df_predictions": df_out,
        "scores_dict": {
            "z": z_scores,
            "iqr": iqr_scores,
            "if": if_scores,
            "gnn": score_gnn,
            "gbm": score_gbm,
            "ensemble": ensemble_score,
        },
    }
