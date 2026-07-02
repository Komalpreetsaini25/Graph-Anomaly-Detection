import os
import json
import time

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Graph Anomaly Detection",
    page_icon="🔭",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Sora:wght@300;400;600;700&display=swap');

/* ── Root colours ── */
:root {
    --bg:      #0A0E17;
    --surface: #111827;
    --card:    #161D2F;
    --border:  #1F2D45;
    --accent:  #3B82F6;
    --gold:    #F59E0B;
    --green:   #10B981;
    --red:     #EF4444;
    --orange:  #F97316;
    --text:    #E2E8F0;
    --muted:   #64748B;
    --mono:    'JetBrains Mono', monospace;
    --sans:    'Sora', sans-serif;
}

/* ── Global ── */
html, body, [class*="css"] {
    font-family: var(--sans) !important;
    background-color: var(--bg) !important;
    color: var(--text) !important;
}

/* ── Main block ── */
.block-container { padding: 1.5rem 2rem 3rem 2rem !important; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] .stRadio label {
    font-family: var(--sans) !important;
    font-size: 0.88rem;
    color: var(--text) !important;
    padding: 6px 0 !important;
}

/* ── Metric card ── */
div[data-testid="metric-container"] {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    padding: 1rem 1.2rem !important;
}
div[data-testid="metric-container"] label {
    font-family: var(--mono) !important;
    font-size: 0.7rem !important;
    letter-spacing: 0.08em !important;
    color: var(--muted) !important;
    text-transform: uppercase !important;
}
div[data-testid="metric-container"] [data-testid="stMetricValue"] {
    font-family: var(--mono) !important;
    font-size: 1.55rem !important;
    color: var(--text) !important;
    font-weight: 700 !important;
}

/* ── Buttons ── */
.stButton button {
    font-family: var(--mono) !important;
    font-size: 0.82rem !important;
    letter-spacing: 0.05em !important;
    border-radius: 8px !important;
    border: 1px solid var(--border) !important;
    background: var(--card) !important;
    color: var(--text) !important;
    transition: all 0.2s ease !important;
}
.stButton button:hover {
    border-color: var(--accent) !important;
    color: var(--accent) !important;
    background: rgba(59,130,246,0.1) !important;
}

/* ── Primary run button ── */
.run-btn button {
    background: linear-gradient(135deg, #1D4ED8, #3B82F6) !important;
    color: white !important;
    border: none !important;
    font-size: 0.9rem !important;
    padding: 0.6rem 1.2rem !important;
}
.run-btn button:hover {
    background: linear-gradient(135deg, #2563EB, #60A5FA) !important;
    color: white !important;
}

/* ── Info/status boxes ── */
.info-box {
    background: var(--card);
    border: 1px solid var(--border);
    border-left: 4px solid var(--accent);
    border-radius: 8px;
    padding: 0.9rem 1.1rem;
    margin-bottom: 1rem;
    font-size: 0.85rem;
    line-height: 1.6;
}
.warn-box {
    background: var(--card);
    border: 1px solid var(--border);
    border-left: 4px solid var(--gold);
    border-radius: 8px;
    padding: 0.9rem 1.1rem;
    margin-bottom: 1rem;
    font-size: 0.85rem;
}
.success-box {
    background: rgba(16, 185, 129, 0.06);
    border: 1px solid rgba(16, 185, 129, 0.3);
    border-radius: 8px;
    padding: 0.9rem 1.1rem;
    margin-bottom: 1rem;
    font-size: 0.85rem;
}

/* ── Section headings ── */
h1 { font-family: var(--sans) !important; font-weight: 700 !important; letter-spacing: -0.02em !important; }
h2 { font-family: var(--sans) !important; font-weight: 600 !important; color: var(--text) !important; font-size: 1.15rem !important; }
h3 { font-family: var(--mono) !important; font-size: 0.85rem !important; color: var(--muted) !important; text-transform: uppercase !important; letter-spacing: 0.08em !important; }

/* ── Tables ── */
.stDataFrame { border-radius: 10px !important; overflow: hidden; }
[data-testid="stTable"] th {
    background: var(--surface) !important;
    font-family: var(--mono) !important;
    font-size: 0.72rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.06em !important;
}

/* ── Tabs ── */
[data-baseweb="tab-list"] {
    background: var(--surface) !important;
    border-radius: 10px !important;
    padding: 4px !important;
    gap: 4px !important;
    border: 1px solid var(--border) !important;
}
[data-baseweb="tab"] {
    font-family: var(--mono) !important;
    font-size: 0.78rem !important;
    letter-spacing: 0.04em !important;
    border-radius: 7px !important;
    color: var(--muted) !important;
}
[aria-selected="true"][data-baseweb="tab"] {
    background: var(--card) !important;
    color: var(--text) !important;
}

/* ── Plot containers ── */
.plot-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1rem;
    margin-bottom: 1.5rem;
}

/* ── Divider ── */
hr { border-color: var(--border) !important; margin: 1.5rem 0 !important; }

/* ── Selectbox / download ── */
[data-testid="stSelectbox"] > div, [data-testid="stDownloadButton"] button {
    background: var(--card) !important;
    border-color: var(--border) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
    font-family: var(--mono) !important;
    font-size: 0.8rem !important;
}
[data-testid="stDownloadButton"] button:hover {
    border-color: var(--green) !important;
    color: var(--green) !important;
}

/* ── Progress ── */
[data-testid="stProgress"] > div > div {
    background: linear-gradient(90deg, #1D4ED8, #3B82F6) !important;
    border-radius: 99px !important;
}

/* ── Expander ── */
[data-testid="stExpander"] {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
}

/* ── Code ── */
code {
    font-family: var(--mono) !important;
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 4px !important;
    padding: 1px 5px !important;
    font-size: 0.8rem !important;
    color: var(--accent) !important;
}
</style>
""",
    unsafe_allow_html=True,
)


DATASET_PATH  = os.path.join("data", "facebook_combined.txt")
OUTPUT_DIR    = "results"
METRICS_PATH  = os.path.join(OUTPUT_DIR, "metrics.json")
PREDICTIONS_PATH = os.path.join(OUTPUT_DIR, "predictions.csv")
REPORT_PATH   = os.path.join(OUTPUT_DIR, "improved_anomaly_report.txt")

PLOT_FILES = {
    "dashboard":        os.path.join(OUTPUT_DIR, "dashboard.png"),
    "training_loss":    os.path.join(OUTPUT_DIR, "training_loss.png"),
    "roc_curves":       os.path.join(OUTPUT_DIR, "roc_curves.png"),
    "pr_curve":         os.path.join(OUTPUT_DIR, "pr_curve.png"),
    "confusion_matrix": os.path.join(OUTPUT_DIR, "confusion_matrix.png"),
    "score_distribution": os.path.join(OUTPUT_DIR, "score_distribution.png"),
    "method_auc":       os.path.join(OUTPUT_DIR, "method_auc.png"),
    "degree_vs_score":  os.path.join(OUTPUT_DIR, "degree_vs_score.png"),
    "graph_viz":        os.path.join(OUTPUT_DIR, "graph_viz.png"),
}


if "results_loaded" not in st.session_state:
    st.session_state.results_loaded = False
if "metrics" not in st.session_state:
    st.session_state.metrics = None
if "df_predictions" not in st.session_state:
    st.session_state.df_predictions = None
if "report" not in st.session_state:
    st.session_state.report = None



def load_existing_results():
    """Load metrics.json, predictions.csv, report.txt from disk."""
    if not os.path.exists(METRICS_PATH):
        return False, "metrics.json not found. Please run the pipeline first."
    try:
        with open(METRICS_PATH) as f:
            metrics = json.load(f)
        df = pd.read_csv(PREDICTIONS_PATH) if os.path.exists(PREDICTIONS_PATH) else None
        report = ""
        if os.path.exists(REPORT_PATH):
            with open(REPORT_PATH) as f:
                report = f.read()
        st.session_state.metrics = metrics
        st.session_state.df_predictions = df
        st.session_state.report = report
        st.session_state.results_loaded = True
        return True, "Results loaded successfully."
    except Exception as e:
        return False, str(e)


def metric_color(key, value):
    """Return a CSS colour class based on typical performance thresholds."""
    good = {"auc_roc": 0.9, "auc_pr": 0.7, "f1": 0.7, "recall": 0.7, "precision": 0.7,
            "accuracy": 0.9, "specificity": 0.9}
    moderate = {"auc_roc": 0.75, "auc_pr": 0.5, "f1": 0.5, "recall": 0.5, "precision": 0.5,
                "accuracy": 0.8, "specificity": 0.8}
    if key not in good:
        return "white"
    if value >= good[key]:
        return "#10B981"
    if value >= moderate[key]:
        return "#F59E0B"
    return "#EF4444"


def fmt(value, pct=False):
    if pct:
        return f"{value * 100:.2f}%"
    return f"{value:.4f}"

run_clicked = False
load_clicked = False

with st.sidebar:
    st.markdown(
        """
        <div style="padding: 0 0 1.2rem 0;">
          <div style="font-family:'JetBrains Mono',monospace; font-size:0.7rem;
                      color:#3B82F6; letter-spacing:0.12em; text-transform:uppercase;
                      margin-bottom:4px;">Graph Anomaly</div>
          <div style="font-family:'Sora',sans-serif; font-size:1.4rem; font-weight:700;
                      color:#E2E8F0; line-height:1.2;">Detection<br>Dashboard</div>
          <div style="font-family:'JetBrains Mono',monospace; font-size:0.68rem;
                      color:#475569; margin-top:6px;">GraphSAGE + GAT + GBM Ensemble</div>
        </div>
        <hr style="border-color:#1F2D45; margin:0 0 1.2rem 0;"/>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Navigation")
    page = st.radio(
        "",
        ["🏠  Overview", "📊  Evaluation", "🖼️  Visualizations", "🔍  Top Anomalies", "📄  Report"],
        label_visibility="collapsed",
    )

    st.markdown("<hr/>", unsafe_allow_html=True)
    st.markdown("### Controls")

    dataset_ok = os.path.exists(DATASET_PATH)
    if not dataset_ok:
        st.markdown(
            '<div class="warn-box">⚠️ Dataset not found.<br>'
            'Place <code>facebook_combined.txt</code> in the <code>data/</code> folder.</div>',
            unsafe_allow_html=True,
        )

  
    st.markdown('<div class="run-btn">', unsafe_allow_html=True)
    run_clicked = st.button("▶  Run Full Pipeline", use_container_width=True,
                             disabled=not dataset_ok)
    st.markdown("</div>", unsafe_allow_html=True)

    load_clicked = st.button("📂  Load Existing Results", use_container_width=True)

    st.markdown("<hr/>", unsafe_allow_html=True)

    
    st.markdown("### Downloads")
    if os.path.exists(REPORT_PATH):
        with open(REPORT_PATH, "rb") as f:
            st.download_button("⬇  Download Report", f, file_name="anomaly_report.txt",
                                mime="text/plain", use_container_width=True)
    else:
        st.button("⬇  Download Report", disabled=True, use_container_width=True)

    if os.path.exists(PREDICTIONS_PATH):
        with open(PREDICTIONS_PATH, "rb") as f:
            st.download_button("⬇  Download Predictions CSV", f,
                                file_name="predictions.csv", mime="text/csv",
                                use_container_width=True)
    else:
        st.button("⬇  Download Predictions CSV", disabled=True, use_container_width=True)

    st.markdown("<hr/>", unsafe_allow_html=True)
    st.markdown(
        '<div style="font-family:\'JetBrains Mono\',monospace; font-size:0.65rem; '
        'color:#475569; line-height:1.7;">'
        'Dataset: Facebook SNAP<br>'
        'Model: GraphSAGE + GAT<br>'
        'Ensemble: GBM + GNN<br>'
        'Loss: Focal Loss (γ=3)<br>'
        'Balancing: SMOTE</div>',
        unsafe_allow_html=True,
    )



if run_clicked:
    st.markdown(
        '<div class="info-box">🚀 Pipeline started. This may take <b>3–8 minutes</b> '
        'depending on your hardware. Do not close the browser tab.</div>',
        unsafe_allow_html=True,
    )

    prog_bar = st.progress(0.0, text="Initialising…")
    status_ph = st.empty()

    def ui_progress(stage, pct):
        prog_bar.progress(min(float(pct), 1.0), text=stage)
        status_ph.markdown(
            f'<div style="font-family:\'JetBrains Mono\',monospace; font-size:0.78rem; '
            f'color:#64748B;">{stage}</div>',
            unsafe_allow_html=True,
        )

    try:
        from backend.pipeline import run_pipeline

        results = run_pipeline(
            dataset_path=DATASET_PATH,
            output_dir=OUTPUT_DIR,
            progress_callback=ui_progress,
        )

        st.session_state.metrics = results["metrics_full"]
        st.session_state.df_predictions = results["df_predictions"]
        st.session_state.report = results["report"]
        st.session_state.results_loaded = True

        prog_bar.progress(1.0, text="Done!")
        status_ph.empty()

        runtime = results["runtime"]
        st.markdown(
            f'<div class="success-box">✅ Pipeline completed in '
            f'<b>{runtime:.1f}s</b>. '
            f'ROC-AUC: <b>{results["metrics"]["auc_roc"]:.4f}</b>  '
            f'F1: <b>{results["metrics"]["f1"]:.4f}</b></div>',
            unsafe_allow_html=True,
        )
        st.balloons()

    except FileNotFoundError as e:
        prog_bar.empty()
        status_ph.empty()
        st.error(str(e))
    except Exception as e:
        prog_bar.empty()
        status_ph.empty()
        st.error(f"Pipeline error: {e}")
        st.exception(e)


if load_clicked:
    ok, msg = load_existing_results()
    if ok:
        st.success(msg)
    else:
        st.error(msg)



if not st.session_state.results_loaded and os.path.exists(METRICS_PATH):
    load_existing_results()



st.markdown(
    """
    <div style="margin-bottom: 0.2rem;">
      <span style="font-family:'JetBrains Mono',monospace; font-size:0.7rem;
                   color:#3B82F6; letter-spacing:0.14em; text-transform:uppercase;">
        Facebook Social Network  ·  SNAP Dataset
      </span>
    </div>
    <h1 style="margin:0 0 0.4rem 0; font-size:2rem; letter-spacing:-0.03em;">
      Graph Anomaly Detection
    </h1>
    <p style="color:#64748B; font-size:0.88rem; margin:0 0 1.5rem 0; max-width:700px;">
      Detecting structurally anomalous nodes using a weighted ensemble of
      Z-score, IQR, Isolation Forest, <b>GraphSAGE+GAT</b> (Focal Loss, SMOTE),
      and <b>Gradient Boosting</b>.  Features include 10 structural + 6 delta
      (pre/post injection) dimensions.
    </p>
    """,
    unsafe_allow_html=True,
)

m = st.session_state.metrics




if "Overview" in page:

    if not st.session_state.results_loaded or m is None:
        st.markdown(
            '<div class="warn-box">'
            '👈  No results found yet. Click <b>Run Full Pipeline</b> in the sidebar '
            'to train the model, or <b>Load Existing Results</b> if you have already run it.</div>',
            unsafe_allow_html=True,
        )

        # Still show architecture info
        st.markdown("## 📐 Architecture Overview")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(
                '<div class="info-box"><b>Model Stack</b><br><br>'
                '① Z-score (statistical baseline)<br>'
                '② IQR (statistical baseline)<br>'
                '③ Isolation Forest (unsupervised ML)<br>'
                '④ GraphSAGE + GAT (GNN, Focal Loss)<br>'
                '⑤ Gradient Boosting (tabular, SMOTE)<br><br>'
                '<b>Ensemble:</b> Z=5% / IQR=5% / IF=10% / GNN=30% / GBM=50%</div>',
                unsafe_allow_html=True,
            )
        with col2:
            st.markdown(
                '<div class="info-box"><b>Anomaly Types Injected</b><br><br>'
                '🤖 <b>Hub Bots (40%)</b> — gain many random connections<br>'
                '🔇 <b>Isolators (35%)</b> — lose most connections suddenly<br>'
                '🌉 <b>Bridge Nodes (25%)</b> — connect distant communities<br><br>'
                '<b>Features:</b> 10 structural + 6 delta (before/after injection)</div>',
                unsafe_allow_html=True,
            )
        st.stop()

    
    st.markdown("## 📦 Dataset Summary")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Nodes",   f'{m.get("n_nodes", "—"):,}')
    c2.metric("Total Edges",   f'{m.get("n_edges", "—"):,}')
    c3.metric("Anomalous Nodes", f'{m.get("n_anomalies", m.get("n_anom", "—")):,}',
              delta="5% injected", delta_color="inverse")
    c4.metric("Normal Nodes",  f'{m.get("n_normal", m.get("n_norm", "—")):,}')

    st.markdown("<br/>", unsafe_allow_html=True)

    st.markdown("## 🏆 Model Performance")

    keys = [
        ("ROC-AUC",     "auc_roc",     False),
        ("PR-AUC",      "auc_pr",      False),
        ("Accuracy",    "accuracy",    True),
        ("Precision",   "precision",   False),
        ("Recall",      "recall",      False),
        ("F1 Score",    "f1",          False),
        ("Specificity", "specificity", False),
    ]

    cols = st.columns(len(keys))
    for col, (label, key, pct) in zip(cols, keys):
        val = m.get(key, None)
        if val is not None:
            display = fmt(val, pct)
            col.metric(label, display)
        else:
            col.metric(label, "—")

    st.markdown("<br/>", unsafe_allow_html=True)


    st.markdown("## 🎯 Confusion Matrix Summary")
    col_a, col_b = st.columns(2)

    with col_a:
        tn = m.get("tn", 0)
        fp = m.get("fp", 0)
        fn = m.get("fn", 0)
        tp = m.get("tp", 0)
        total = tn + fp + fn + tp

        cm_data = {
            "": ["Actual Normal", "Actual Anomaly"],
            "Predicted Normal": [f"✅ TN = {tn:,}", f"❌ FN = {fn}"],
            "Predicted Anomaly": [f"⚠️ FP = {fp}", f"✅ TP = {tp}"],
        }
        st.dataframe(
            pd.DataFrame(cm_data).set_index(""),
            use_container_width=True,
        )

    with col_b:
        n_anom = m.get("n_anomalies", m.get("n_anom", tp + fn))
        n_norm = m.get("n_normal",   m.get("n_norm",  tn + fp))
        st.markdown(
            f'<div class="info-box">'
            f'<b>Anomaly Detection</b><br>'
            f'Caught: <b>{tp}</b> of {n_anom} anomalies → Recall = '
            f'<b style="color:#10B981">{m.get("recall",0)*100:.1f}%</b><br>'
            f'Missed: <b>{fn}</b> → Miss rate = <b style="color:#EF4444">'
            f'{fn/max(n_anom,1)*100:.1f}%</b><br><br>'
            f'<b>Normal Node Protection</b><br>'
            f'Correct: <b>{tn:,}</b> of {n_norm:,} → Specificity = '
            f'<b style="color:#10B981">{m.get("specificity",0)*100:.1f}%</b><br>'
            f'False alarms: <b>{fp}</b> → FPR = '
            f'<b>{fp/max(n_norm,1)*100:.1f}%</b><br><br>'
            f'Precision@K: <b>{m.get("precision_k",0):.4f}</b>  (K={m.get("K","—")})'
            f'</div>',
            unsafe_allow_html=True,
        )

    
    st.markdown("## 📐 Architecture")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            '<div class="info-box"><b>GNN Architecture</b><br><br>'
            'SAGEConv → BatchNorm → ELU<br>'
            'SAGEConv → BatchNorm → ELU<br>'
            'GATConv (2 heads) → ELU<br>'
            'Linear → ELU → BN → Drop<br>'
            'Linear → ELU → Linear(2)<br></div>',
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            '<div class="info-box"><b>Training Details</b><br><br>'
            'Epochs: 300<br>'
            'Optimizer: AdamW (lr=0.01)<br>'
            'Scheduler: Cosine Annealing<br>'
            'Loss: Focal Loss (γ=3.0)<br>'
            'Balancing: SMOTE</div>',
            unsafe_allow_html=True,
        )
    with col3:
        runtime = m.get("runtime_seconds", None)
        thr = m.get("threshold", None)
        st.markdown(
            f'<div class="info-box"><b>Run Info</b><br><br>'
            f'Runtime: <b>{runtime:.1f}s</b><br>'
            f'Best Threshold: <b>{thr:.4f}</b><br>'
            f'Device: auto (CPU/CUDA)<br>'
            f'Split: 80/20 stratified<br>'
            f'Feature Dims: 16</div>',
            unsafe_allow_html=True,
        )



elif "Evaluation" in page:

    if not st.session_state.results_loaded or m is None:
        st.warning("Run or load the pipeline first.")
        st.stop()

    st.markdown("## 📊 Detailed Evaluation")


    st.markdown("### Method-wise Performance Comparison")
    method_aucs = m.get("method_aucs", {})
    if method_aucs:
        rows = []
        for name, info in method_aucs.items():
            rows.append({
                "Method":   name,
                "ROC-AUC":  f'{info["auc"]:.4f}',
                "PR-AUC":   f'{info["ap"]:.4f}',
                "F1@95%":   f'{info["f1_95"]:.4f}',
            })
        df_methods = pd.DataFrame(rows)
        st.dataframe(df_methods, use_container_width=True, hide_index=True)

    st.markdown("<br/>", unsafe_allow_html=True)

    
    st.markdown("### Final Ensemble Metrics")
    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown("#### Classification Metrics")
        metric_rows = [
            ("ROC-AUC",     m.get("auc_roc"),    False),
            ("PR-AUC",      m.get("auc_pr"),      False),
            ("Accuracy",    m.get("accuracy"),    True),
            ("F1 Score",    m.get("f1"),          False),
            ("Precision",   m.get("precision"),   False),
            ("Recall",      m.get("recall"),      False),
            ("Specificity", m.get("specificity"), False),
            ("Precision@K", m.get("precision_k"), False),
        ]
        for label, val, pct in metric_rows:
            if val is not None:
                display = fmt(val, pct)
                color = metric_color(label.lower().replace("-", "_").replace(" ", "_"),
                                     val)
                st.markdown(
                    f'<div style="display:flex; justify-content:space-between; '
                    f'padding:5px 8px; border-bottom:1px solid #1F2D45;">'
                    f'<span style="font-family:\'JetBrains Mono\',monospace; '
                    f'font-size:0.8rem; color:#64748B;">{label}</span>'
                    f'<span style="font-family:\'JetBrains Mono\',monospace; '
                    f'font-size:0.85rem; font-weight:600; color:{color};">{display}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

    with col_r:
        st.markdown("#### Confusion Matrix Detail")
        tn = m.get("tn", 0)
        fp = m.get("fp", 0)
        fn = m.get("fn", 0)
        tp = m.get("tp", 0)
        K  = m.get("K", "—")

        rows_cm = [
            ("True Positives (TP)",  tp, "correctly flagged anomalies"),
            ("False Positives (FP)", fp, "normal nodes wrongly flagged"),
            ("True Negatives (TN)",  tn, "correctly passed normals"),
            ("False Negatives (FN)", fn, "missed anomalies"),
        ]
        for label, val, desc in rows_cm:
            color = "#10B981" if label.startswith("True") else "#EF4444"
            st.markdown(
                f'<div style="display:flex; justify-content:space-between; align-items:center; '
                f'padding:6px 8px; border-bottom:1px solid #1F2D45;">'
                f'<div><span style="font-family:\'JetBrains Mono\',monospace; '
                f'font-size:0.8rem; color:#64748B;">{label}</span><br>'
                f'<span style="font-size:0.7rem; color:#334155;">{desc}</span></div>'
                f'<span style="font-family:\'JetBrains Mono\',monospace; '
                f'font-size:0.9rem; font-weight:700; color:{color};">{val:,}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

        
        st.markdown("<br/>", unsafe_allow_html=True)
        pk = m.get("precision_k", 0)
        st.markdown(
            f'<div class="info-box"><b>Ranking Evaluation</b><br>'
            f'Precision@{K} = <b>{pk:.4f}</b><br>'
            f'(What fraction of top-{K} predicted nodes are real anomalies)</div>',
            unsafe_allow_html=True,
        )


    st.markdown("<br/>", unsafe_allow_html=True)
    st.markdown("### Confusion Matrix Heatmap")
    _cm_img = PLOT_FILES["confusion_matrix"]
    if os.path.exists(_cm_img):
        st.image(_cm_img, use_column_width=True)
    else:
        st.info("Run the pipeline to generate the confusion matrix plot.")



elif "Visualizations" in page:

    if not st.session_state.results_loaded or m is None:
        st.warning("Run or load the pipeline first.")
        st.stop()

    st.markdown("## 🖼️ Visualizations")

    tab_dash, tab_roc, tab_pr, tab_dist, tab_auc, tab_deg, tab_graph, tab_loss = st.tabs([
        "Dashboard", "ROC Curves", "PR Curve", "Score Dist.", "AUC Compare",
        "Degree Plot", "Graph Viz", "Training Loss",
    ])

    with tab_dash:
        st.markdown("### Full 6-Panel Dashboard")
        _p = PLOT_FILES["dashboard"]
        if os.path.exists(_p):
            st.image(_p, use_column_width=True)
        else:
            st.info("Run the pipeline to generate the dashboard.")

    with tab_roc:
        st.markdown("### ROC Curves — All Methods")
        st.markdown(
            '<div class="info-box">The ROC curve shows the trade-off between '
            'True Positive Rate and False Positive Rate at different thresholds. '
            'AUC closer to 1.0 = better detector.</div>',
            unsafe_allow_html=True,
        )
        _p = PLOT_FILES["roc_curves"]
        if os.path.exists(_p):
            st.image(_p, use_column_width=True)
        else:
            st.info("Run the pipeline to generate this plot.")

    with tab_pr:
        st.markdown("### Precision-Recall Curve")
        st.markdown(
            '<div class="info-box">The PR curve is more informative than ROC for '
            'class-imbalanced datasets. Area Under PR = Average Precision (AP).</div>',
            unsafe_allow_html=True,
        )
        _p = PLOT_FILES["pr_curve"]
        if os.path.exists(_p):
            st.image(_p, use_column_width=True)
        else:
            st.info("Run the pipeline to generate this plot.")

    with tab_dist:
        st.markdown("### Anomaly Score Distribution")
        st.markdown(
            '<div class="info-box">Ideal separation: anomaly distribution shifted '
            'to the right, normal distribution peaked on the left. '
            'The dashed line is the optimal decision threshold.</div>',
            unsafe_allow_html=True,
        )
        _p = PLOT_FILES["score_distribution"]
        if os.path.exists(_p):
            st.image(_p, use_column_width=True)
        else:
            st.info("Run the pipeline to generate this plot.")

    with tab_auc:
        st.markdown("### Method-wise AUC Comparison")
        _p = PLOT_FILES["method_auc"]
        if os.path.exists(_p):
            st.image(_p, use_column_width=True)

        method_aucs = m.get("method_aucs", {})
        if method_aucs:
            rows = [
                {"Method": k, "AUC": f'{v["auc"]:.4f}', "AP": f'{v["ap"]:.4f}'}
                for k, v in method_aucs.items()
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with tab_deg:
        st.markdown("### Degree vs Anomaly Score")
        st.markdown(
            '<div class="info-box">Hub bots have high degree + high anomaly score. '
            'Isolators have low degree + high anomaly score. '
            'The horizontal line is the decision threshold.</div>',
            unsafe_allow_html=True,
        )
        _p = PLOT_FILES["degree_vs_score"]
        if os.path.exists(_p):
            st.image(_p, use_column_width=True)
        else:
            st.info("Run the pipeline to generate this plot.")

    with tab_graph:
        st.markdown("### Graph Visualization (500-node sample)")
        st.markdown(
            '<div class="info-box">'
            '<span style="color:#10B981">■</span> True Positive  &nbsp;'
            '<span style="color:#EF4444">■</span> False Negative  &nbsp;'
            '<span style="color:#F97316">■</span> False Positive  &nbsp;'
            '<span style="color:#3B82F6">■</span> True Negative'
            '</div>',
            unsafe_allow_html=True,
        )
        _p = PLOT_FILES["graph_viz"]
        if os.path.exists(_p):
            st.image(_p, use_column_width=True)
        else:
            st.info("Run the pipeline to generate this plot.")

    with tab_loss:
        st.markdown("### GNN Training Loss Curve")
        st.markdown(
            '<div class="info-box">Focal Loss guides the GNN to focus on '
            'hard-to-classify anomaly examples. γ=3.0 for aggressive class imbalance '
            'correction.</div>',
            unsafe_allow_html=True,
        )
        _p = PLOT_FILES["training_loss"]
        if os.path.exists(_p):
            st.image(_p, use_column_width=True)
        else:
            st.info("Run the pipeline to generate this plot.")



elif "Top Anomalies" in page:

    if not st.session_state.results_loaded or m is None:
        st.warning("Run or load the pipeline first.")
        st.stop()

    st.markdown("## 🔍 Top Predicted Anomalies")

    df = st.session_state.df_predictions
    if df is None:
        st.warning("Predictions CSV not found. Run the pipeline first.")
        st.stop()

     
    col_ctrl1, col_ctrl2, col_ctrl3 = st.columns(3)
    with col_ctrl1:
        top_n = st.selectbox("Show top N nodes", [10, 20, 50, 100, 200], index=1)
    with col_ctrl2:
        filter_mode = st.selectbox(
            "Filter by label",
            ["All nodes", "True Positives only", "False Positives only",
             "Anomalies only (any)"],
        )
    with col_ctrl3:
        sort_col = st.selectbox(
            "Sort by score",
            ["Ensemble_Score", "GNN_Score", "GradBoost_Score", "IsoForest_Score"],
        )

    df_sorted = df.sort_values(sort_col, ascending=False).copy()

    # Apply filter
    if filter_mode == "True Positives only":
        df_sorted = df_sorted[(df_sorted["True_Label"] == 1) & (df_sorted["Predicted"] == 1)]
    elif filter_mode == "False Positives only":
        df_sorted = df_sorted[(df_sorted["True_Label"] == 0) & (df_sorted["Predicted"] == 1)]
    elif filter_mode == "Anomalies only (any)":
        df_sorted = df_sorted[df_sorted["True_Label"] == 1]

    df_top = df_sorted.head(top_n).reset_index(drop=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Showing", f"{len(df_top)} nodes")
    c2.metric("True Anomalies in view",
              f'{int(df_top["True_Label"].sum())} / {len(df_top)}')
    c3.metric("Precision in view",
              f'{df_top["True_Label"].mean()*100:.1f}%')

    st.markdown("<br/>", unsafe_allow_html=True)


    display_cols = ["Node", "Ensemble_Score", "GNN_Score", "GradBoost_Score",
                    "IsoForest_Score", "True_Label", "Predicted"]
    display_cols = [c for c in display_cols if c in df_top.columns]

    
    df_display = df_top[display_cols].copy()
    for col in ["Ensemble_Score", "GNN_Score", "GradBoost_Score", "IsoForest_Score"]:
        if col in df_display:
            df_display[col] = df_display[col].round(4)

    
    def row_label(r):
        if r["True_Label"] == 1 and r["Predicted"] == 1:
            return "✅ TP"
        if r["True_Label"] == 1 and r["Predicted"] == 0:
            return "❌ FN"
        if r["True_Label"] == 0 and r["Predicted"] == 1:
            return "⚠️ FP"
        return "✔ TN"

    df_display["Status"] = df_top.apply(row_label, axis=1)

    st.dataframe(
        df_display.drop(columns=["True_Label", "Predicted"], errors="ignore"),
        use_container_width=True,
        hide_index=True,
    )

  
    csv_bytes = df_display.to_csv(index=False).encode()
    st.download_button(
        f"⬇  Download top-{top_n} table as CSV",
        csv_bytes,
        file_name=f"top_{top_n}_anomalies.csv",
        mime="text/csv",
    )


elif "Report" in page:

    st.markdown("## 📄 Full Analysis Report")

    report = st.session_state.report
    if not report:
        if os.path.exists(REPORT_PATH):
            with open(REPORT_PATH) as f:
                report = f.read()
        else:
            st.warning("Report not found. Run the pipeline first.")
            st.stop()

    st.markdown(
        f'<div style="background:#111827; border:1px solid #1F2D45; border-radius:10px; '
        f'padding:1.5rem 2rem; font-family:\'JetBrains Mono\',monospace; '
        f'font-size:0.78rem; line-height:1.9; color:#94A3B8; white-space:pre-wrap;">'
        f'{report}'
        f'</div>',
        unsafe_allow_html=True,
    )


    st.markdown("<br/>", unsafe_allow_html=True)
    if os.path.exists(REPORT_PATH):
        with open(REPORT_PATH, "rb") as f:
            st.download_button(
                "⬇  Download Report as .txt",
                f,
                file_name="anomaly_report.txt",
                mime="text/plain",
            )
