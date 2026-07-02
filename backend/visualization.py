

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import networkx as nx


DARK  = "#0D1117"
PANEL = "#161B22"
BLUE  = "#58A6FF"
RED   = "#F85149"
GOLD  = "#E3B341"
GREEN = "#3FB950"
GRAY  = "#8B949E"
ORANGE= "#FFA657"


def _panel(ax, title):
    ax.set_facecolor(PANEL)
    for s in ax.spines.values():
        s.set_edgecolor("#30363D")
    ax.tick_params(colors=GRAY, labelsize=8)
    ax.xaxis.label.set_color(GRAY)
    ax.yaxis.label.set_color(GRAY)
    ax.set_title(title, color="white", fontsize=9, fontweight="bold", pad=7)
    return ax



def plot_training_loss(train_losses):
    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor(DARK)
    ax = _panel(ax, "GNN Training Loss (Focal Loss)")
    smooth = np.convolve(train_losses, np.ones(8) / 8, mode="valid")
    ax.plot(train_losses, color=BLUE, lw=0.7, alpha=0.3)
    ax.plot(range(7, len(train_losses)), smooth, color=BLUE, lw=2, label="Smoothed")
    ax.fill_between(range(7, len(train_losses)), smooth, alpha=0.10, color=BLUE)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Focal Loss")
    ax.legend(fontsize=8, facecolor=PANEL, labelcolor="white")
    ax.grid(alpha=0.10)
    plt.tight_layout()
    return fig


def plot_roc_curves(method_aucs, labels):
    from sklearn.metrics import roc_curve, roc_auc_score

    fig, ax = plt.subplots(figsize=(9, 6))
    fig.patch.set_facecolor(DARK)
    ax = _panel(ax, "ROC Curves — All Methods")

    colors_ = [GRAY, GRAY, ORANGE, BLUE, GREEN, RED]
    styles_ = [":", "--", "-.", "-", "--", "-"]
    widths_ = [1, 1, 1.5, 1.5, 1.5, 2.5]

    for (name, info), col, sty, lw in zip(
        method_aucs.items(), colors_, styles_, widths_
    ):
        ax.plot(
            info["fpr"],
            info["tpr"],
            color=col,
            ls=sty,
            lw=lw,
            label=f"{name} ({info['auc']:.3f})",
        )

    ax.plot([0, 1], [0, 1], color="#444", lw=1, linestyle="--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(fontsize=8, facecolor=PANEL, labelcolor="white", loc="lower right")
    ax.grid(alpha=0.10)
    plt.tight_layout()
    return fig


def plot_pr_curve(pr_curve, auc_pr, best_rec, best_prec, best_f1):
    fig, ax = plt.subplots(figsize=(9, 6))
    fig.patch.set_facecolor(DARK)
    ax = _panel(ax, "Precision-Recall Curve (Ensemble)")

    recall_vals = pr_curve["recall"]
    precision_vals = pr_curve["precision"]

    ax.plot(recall_vals, precision_vals, color=GREEN, lw=2.5,
            label=f"Ensemble  AP={auc_pr:.4f}")
    ax.scatter([best_rec], [best_prec], color=GOLD, s=140, zorder=6,
               label=f"Best F1 = {best_f1:.4f}")
    ax.fill_between(recall_vals, precision_vals, alpha=0.10, color=GREEN)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(fontsize=8, facecolor=PANEL, labelcolor="white")
    ax.grid(alpha=0.10)
    plt.tight_layout()
    return fig


def plot_confusion_matrix(tn, fp, fn, tp):
    fig, ax = plt.subplots(figsize=(7, 5))
    fig.patch.set_facecolor(DARK)
    ax = _panel(ax, f"Confusion Matrix  (TP={tp} | FP={fp} | TN={tn:,} | FN={fn})")

    cm_arr = np.array([[tn, fp], [fn, tp]])
    cm_pct = cm_arr.astype(float) / cm_arr.sum(axis=1, keepdims=True) * 100
    cm_labels = [
        ["True Negative\n(Normal→Normal)", "False Positive\n(Normal→Anomaly)"],
        ["False Negative\n(Anomaly→Normal)", "True Positive\n(Anomaly→Anomaly)"],
    ]

    im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
    for i in range(2):
        for j in range(2):
            clr = "white" if cm_pct[i, j] > 50 else GRAY
            ax.text(
                j, i,
                f"{cm_labels[i][j]}\n\n{cm_arr[i,j]:,}\n({cm_pct[i,j]:.1f}%)",
                ha="center", va="center", color=clr, fontsize=8, fontweight="bold",
            )

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted: Normal", "Predicted: Anomaly"],
                        color=GRAY, fontsize=8)
    ax.set_yticklabels(["Actual: Normal", "Actual: Anomaly"],
                        color=GRAY, fontsize=8)
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.ax.tick_params(colors=GRAY, labelsize=7)
    cb.set_label("Row %", color=GRAY, fontsize=7)
    plt.tight_layout()
    return fig


def plot_score_distribution(ensemble_score, labels, best_thr, n_norm, n_anom):
    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor(DARK)
    ax = _panel(ax, "Ensemble Anomaly Score Distribution")

    ax.hist(ensemble_score[labels == 0], bins=60, color=BLUE, alpha=0.75,
            density=True, label=f"Normal ({n_norm:,})")
    ax.hist(ensemble_score[labels == 1], bins=25, color=RED, alpha=0.85,
            density=True, label=f"Anomalous ({n_anom})")
    ax.axvline(best_thr, color=GOLD, lw=2, linestyle="--",
               label=f"Threshold = {best_thr:.3f}")
    ax.set_xlabel("Anomaly Score")
    ax.set_ylabel("Density")
    ax.legend(fontsize=8, facecolor=PANEL, labelcolor="white")
    ax.grid(alpha=0.10)
    plt.tight_layout()
    return fig


def plot_method_auc_comparison(method_aucs):
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor(DARK)
    ax = _panel(ax, "Method-wise ROC-AUC Comparison")

    names_bar = list(method_aucs.keys())
    aucs_bar = [info["auc"] for info in method_aucs.values()]
    cols_bar = [GRAY, GRAY, ORANGE, BLUE, GREEN, RED]

    bars = ax.bar(names_bar, aucs_bar, color=cols_bar, alpha=0.85, width=0.6)
    for bar, v in zip(bars, aucs_bar):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{v:.4f}",
            ha="center", color="white", fontsize=8, fontweight="bold",
        )

    ax.set_ylim(0, 1.12)
    ax.set_ylabel("ROC-AUC")
    ax.tick_params(axis="x", labelsize=7, rotation=15)
    ax.axhline(0.9, color=GOLD, lw=1, linestyle="--", alpha=0.5, label="0.90 line")
    ax.legend(fontsize=8, facecolor=PANEL, labelcolor="white")
    ax.grid(alpha=0.10, axis="y")
    plt.tight_layout()
    return fig


def plot_degree_vs_score(G, ensemble_score, labels, best_thr):
    N = G.number_of_nodes()
    degrees = np.array([G.degree(n) for n in range(N)])

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor(DARK)
    ax = _panel(ax, "Degree vs Anomaly Score")

    ax.scatter(degrees[labels == 0], ensemble_score[labels == 0],
               s=15, alpha=0.4, color=BLUE, label="Normal")
    ax.scatter(degrees[labels == 1], ensemble_score[labels == 1],
               s=40, alpha=0.8, color=RED, label="Anomaly")
    ax.axhline(best_thr, color=GOLD, lw=2, linestyle="--", label="Threshold")
    ax.set_xlabel("Node Degree")
    ax.set_ylabel("Anomaly Score")
    ax.legend(fontsize=8, facecolor=PANEL, labelcolor="white")
    ax.grid(alpha=0.10)
    plt.tight_layout()
    return fig


def plot_graph_visualization(G, labels, y_pred, sample_size=500, seed=42):
    rng = np.random.default_rng(seed)
    sample_nodes = rng.choice(list(G.nodes()), min(sample_size, G.number_of_nodes()),
                               replace=False)
    H = G.subgraph(sample_nodes)

    fig, ax = plt.subplots(figsize=(12, 10))
    fig.patch.set_facecolor(DARK)
    ax.set_facecolor(DARK)
    ax.set_title("Graph Visualization of Anomalies (500-node sample)",
                 color="white", fontsize=12, fontweight="bold")

    pos = nx.spring_layout(H, seed=seed)

    node_colors = []
    for n in H.nodes():
        if labels[n] == 1 and y_pred[n] == 1:
            node_colors.append(GREEN)
        elif labels[n] == 1 and y_pred[n] == 0:
            node_colors.append(RED)
        elif labels[n] == 0 and y_pred[n] == 1:
            node_colors.append(ORANGE)
        else:
            node_colors.append(BLUE)

    node_sizes = [100 if labels[n] == 1 else 20 for n in H.nodes()]

    nx.draw_networkx_edges(H, pos, alpha=0.12, width=0.4, edge_color=GRAY, ax=ax)
    nx.draw_networkx_nodes(H, pos, node_color=node_colors,
                           node_size=node_sizes, alpha=0.85, ax=ax)

    legend_items = [
        mpatches.Patch(color=GREEN, label="True Positive"),
        mpatches.Patch(color=RED, label="False Negative"),
        mpatches.Patch(color=ORANGE, label="False Positive"),
        mpatches.Patch(color=BLUE, label="True Negative"),
    ]
    ax.legend(handles=legend_items, facecolor=PANEL, labelcolor="white", fontsize=9)
    ax.axis("off")
    plt.tight_layout()
    return fig


def plot_full_dashboard(
    train_losses, method_aucs, pr_curve, auc_pr, best_rec, best_prec,
    ensemble_score, labels, best_thr, n_norm, n_anom, tn, fp, fn, tp,
    metrics
):
    """6-panel dark theme dashboard — saved to file."""
    fig = plt.figure(figsize=(24, 16))
    fig.patch.set_facecolor(DARK)

    auc_roc = metrics["auc_roc"]
    f1 = metrics["f1"]
    acc = metrics["accuracy"]
    prec = metrics["precision"]
    rec = metrics["recall"]
    spec = metrics["specificity"]
    prec_k = metrics["precision_k"]
    K = metrics["K"]

    fig.suptitle(
        f"Improved Graph Anomaly Detection  ·  Facebook Social Network\n"
        f"GraphSAGE + GAT + Gradient Boosting Ensemble  |  "
        f"ROC-AUC = {auc_roc:.4f}   F1 = {f1:.4f}   Accuracy = {acc*100:.2f}%",
        color="white", fontsize=13, fontweight="bold", y=0.99,
    )

    gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.35,
                           left=0.06, right=0.97, top=0.93, bottom=0.08)

    
    ax = _panel(fig.add_subplot(gs[0, 0]), "A — GNN Training Loss (Focal Loss)")
    smooth = np.convolve(train_losses, np.ones(8) / 8, mode="valid")
    ax.plot(train_losses, color=BLUE, lw=0.7, alpha=0.3)
    ax.plot(range(7, len(train_losses)), smooth, color=BLUE, lw=2, label="Smoothed")
    ax.fill_between(range(7, len(train_losses)), smooth, alpha=0.10, color=BLUE)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Focal Loss")
    ax.legend(fontsize=8, facecolor=PANEL, labelcolor="white")
    ax.grid(alpha=0.10)

   
    ax = _panel(fig.add_subplot(gs[0, 1]), "B — ROC Curves (All Methods)")
    colors_ = [GRAY, GRAY, ORANGE, BLUE, GREEN, RED]
    styles_ = [":", "--", "-.", "-", "--", "-"]
    widths_ = [1, 1, 1.5, 1.5, 1.5, 2.5]
    for (name, info), col, sty, lw in zip(method_aucs.items(), colors_, styles_, widths_):
        ax.plot(info["fpr"], info["tpr"], color=col, ls=sty, lw=lw,
                label=f"{name} ({info['auc']:.3f})")
    ax.plot([0, 1], [0, 1], color="#444", lw=1, linestyle="--")
    ax.set_xlabel("FPR")
    ax.set_ylabel("TPR")
    ax.legend(fontsize=6.5, facecolor=PANEL, labelcolor="white", loc="lower right")
    ax.grid(alpha=0.10)


    ax = _panel(fig.add_subplot(gs[0, 2]), "C — Precision-Recall Curve (Ensemble)")
    ax.plot(pr_curve["recall"], pr_curve["precision"], color=GREEN, lw=2.5,
            label=f"Ensemble  AP={auc_pr:.4f}")
    ax.scatter([best_rec], [best_prec], color=GOLD, s=140, zorder=6,
               label=f"Best F1 = {f1:.4f}")
    ax.fill_between(pr_curve["recall"], pr_curve["precision"], alpha=0.10, color=GREEN)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(fontsize=8, facecolor=PANEL, labelcolor="white")
    ax.grid(alpha=0.10)

    ax = _panel(fig.add_subplot(gs[1, 0]), "D — Ensemble Anomaly Score Distribution")
    ax.hist(ensemble_score[labels == 0], bins=60, color=BLUE, alpha=0.75,
            density=True, label=f"Normal ({n_norm:,})")
    ax.hist(ensemble_score[labels == 1], bins=25, color=RED, alpha=0.85,
            density=True, label=f"Anomalous ({n_anom})")
    ax.axvline(best_thr, color=GOLD, lw=2, linestyle="--",
               label=f"Threshold = {best_thr:.3f}")
    ax.set_xlabel("Anomaly Score")
    ax.set_ylabel("Density")
    ax.legend(fontsize=8, facecolor=PANEL, labelcolor="white")
    ax.grid(alpha=0.10)

   
    ax = _panel(fig.add_subplot(gs[1, 1]),
                f"E — Confusion Matrix  (TP={tp} | FP={fp} | TN={tn:,} | FN={fn})")
    cm_arr = np.array([[tn, fp], [fn, tp]])
    cm_pct = cm_arr.astype(float) / cm_arr.sum(axis=1, keepdims=True) * 100
    cm_labels = [
        ["True Negative\n(Normal → Normal)", "False Positive\n(Normal → Anomaly)"],
        ["False Negative\n(Anomaly → Normal)", "True Positive\n(Anomaly → Anomaly)"],
    ]
    im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
    for i in range(2):
        for j in range(2):
            clr = "white" if cm_pct[i, j] > 50 else GRAY
            ax.text(j, i,
                    f"{cm_labels[i][j]}\n\n{cm_arr[i,j]:,}\n({cm_pct[i,j]:.1f}%)",
                    ha="center", va="center", color=clr, fontsize=8, fontweight="bold")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted: Normal", "Predicted: Anomaly"], color=GRAY, fontsize=8)
    ax.set_yticklabels(["Actual: Normal", "Actual: Anomaly"], color=GRAY, fontsize=8)
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.ax.tick_params(colors=GRAY, labelsize=7)
    cb.set_label("Row %", color=GRAY, fontsize=7)

   
    ax = _panel(fig.add_subplot(gs[1, 2]), "F — Method-wise AUC Comparison")
    names_bar = list(method_aucs.keys())
    aucs_bar = [info["auc"] for info in method_aucs.values()]
    cols_bar = [GRAY, GRAY, ORANGE, BLUE, GREEN, RED]
    bars = ax.bar(names_bar, aucs_bar, color=cols_bar, alpha=0.85, width=0.6)
    for bar, v in zip(bars, aucs_bar):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{v:.4f}", ha="center", color="white", fontsize=8, fontweight="bold")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("ROC-AUC")
    ax.tick_params(axis="x", labelsize=7, rotation=15)
    ax.axhline(0.9, color=GOLD, lw=1, linestyle="--", alpha=0.5, label="0.90 line")
    ax.legend(fontsize=8, facecolor=PANEL, labelcolor="white")
    ax.grid(alpha=0.10, axis="y")

   
    fig.text(
        0.5, 0.005,
        f"TP={tp}  │  FP={fp}  │  TN={tn:,}  │  FN={fn}  │  "
        f"Precision={prec:.4f}  │  Recall={rec:.4f}  │  "
        f"Specificity={spec:.4f}  │  Accuracy={acc*100:.2f}%  │  "
        f"Precision@{K}={prec_k:.4f}",
        ha="center", color=GOLD, fontsize=8.5, fontweight="bold",
    )

    return fig
