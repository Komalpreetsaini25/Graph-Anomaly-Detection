# Graph Anomaly Detection Dashboard

A professional interactive dashboard for detecting structurally anomalous nodes in the Facebook Social Network (SNAP) dataset, powered by a **GraphSAGE + GAT + Gradient Boosting** ensemble with a Streamlit frontend.

---

## Project Structure

```
graph-anomaly-dashboard/
│
├── app.py                        ← Streamlit frontend (run this)
├── backend/
│   ├── __init__.py
│   ├── pipeline.py               ← End-to-end orchestrator
│   ├── model.py                  ← GraphAnomalyNet (SAGE+GAT) + FocalLoss
│   ├── features.py               ← 16-dim structural + delta features
│   ├── anomaly_injection.py      ← Hub bot / Isolator / Bridge injection
│   ├── evaluation.py             ← Ensemble scoring + all metrics
│   └── visualization.py          ← All matplotlib plot functions
│
├── data/
│   └── facebook_combined.txt     ← ← ← PLACE DATASET HERE
│
├── results/                      ← Auto-created, stores all outputs
│   ├── metrics.json
│   ├── predictions.csv
│   ├── improved_anomaly_report.txt
│   └── *.png  (all plot images)
│
├── requirements.txt
└── README.md
```

---

## Step-by-Step Setup (Mac + VS Code)

### 1. Download the Repository / Project Files

Place all files in a folder, e.g. `~/projects/graph-anomaly-dashboard/`.

Open the folder in VS Code:
```bash
code ~/projects/graph-anomaly-dashboard
```

---

### 2. Download the Dataset

1. Go to: [https://snap.stanford.edu/data/ego-Facebook.html](https://snap.stanford.edu/data/ego-Facebook.html)
2. Download **facebook_combined.txt.gz**
3. Unzip it:
   ```bash
   gunzip facebook_combined.txt.gz
   ```
4. Move the file into the `data/` folder:
   ```bash
   mv facebook_combined.txt ~/projects/graph-anomaly-dashboard/data/
   ```

---

### 3. Create a Virtual Environment

Open a terminal in VS Code (`Terminal → New Terminal`) and run:

```bash
cd ~/projects/graph-anomaly-dashboard
python3 -m venv venv
```

---

### 4. Activate the Virtual Environment

```bash
source venv/bin/activate
```

You should see `(venv)` at the start of your terminal prompt.

---

### 5. Install Requirements

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note on PyTorch Geometric:** If the above doesn't install `torch_geometric` correctly, run:
> ```bash
> pip install torch torchvision torchaudio
> pip install torch_geometric
> pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv \
>     -f https://data.pyg.org/whl/torch-2.1.0+cpu.html
> ```

---

### 6. Run the Streamlit Dashboard

```bash
streamlit run app.py
```

Your browser will open automatically at `http://localhost:8501`.

---

## Using the Dashboard

### First Run
1. Click **▶ Run Full Pipeline** in the sidebar.
2. Wait ~3–8 minutes (CPU) for training to complete.
3. Results are saved to `results/` and the dashboard updates automatically.

### Subsequent Runs
- Click **📂 Load Existing Results** to view saved results without retraining.
- The page **never retrains automatically** on refresh.

### Navigation Tabs
| Tab | Contents |
|-----|----------|
| 🏠 Overview | Dataset cards, performance cards, architecture |
| 📊 Evaluation | Metrics table, method comparison, confusion matrix |
| 🖼️ Visualizations | ROC, PR curve, score distribution, graph viz, training loss |
| 🔍 Top Anomalies | Filtered, sortable table of top predicted anomalous nodes |
| 📄 Report | Full text report with all metrics |

### Download Buttons
- **Download Report** → `improved_anomaly_report.txt`
- **Download Predictions CSV** → `predictions.csv` (one row per node)

---

## Model Details

| Component | Details |
|-----------|---------|
| GNN | GraphSAGE → GraphSAGE → GAT (2 heads) → MLP |
| Loss | Focal Loss (γ=3.0) for class imbalance |
| Balancing | SMOTE oversampling on training set |
| Optimizer | AdamW + Cosine Annealing scheduler |
| Epochs | 300 with best-F1 checkpointing |
| Features | 16-dim: 10 structural + 6 delta (pre/post injection) |
| Ensemble | Z=5%, IQR=5%, IF=10%, GNN=30%, GBM=50% |
| Threshold | Optimal F1 sweep over PR curve |

## Anomaly Types

| Type | Fraction | Description |
|------|----------|-------------|
| Hub Bots | 40% | Nodes that gain ≥15 random new connections |
| Isolators | 35% | Nodes that lose 85% of their edges |
| Bridge Nodes | 25% | Nodes connecting distant communities |

---

## Output Files

After running the pipeline, the `results/` folder contains:

| File | Description |
|------|-------------|
| `metrics.json` | All numeric metrics in JSON |
| `predictions.csv` | Per-node scores + labels + predictions |
| `improved_anomaly_report.txt` | Full text report |
| `dashboard.png` | 6-panel summary dashboard |
| `roc_curves.png` | ROC curves for all methods |
| `pr_curve.png` | Precision-Recall curve |
| `confusion_matrix.png` | Confusion matrix heatmap |
| `score_distribution.png` | Anomaly score distribution |
| `method_auc.png` | Method-wise AUC bar chart |
| `degree_vs_score.png` | Degree vs anomaly score scatter |
| `graph_viz.png` | 500-node sampled graph visualization |
| `training_loss.png` | GNN training loss curve |

---

## Troubleshooting

**`ModuleNotFoundError: No module named 'torch_geometric'`**
→ See step 5 above for the extra PyG install commands.

**`FileNotFoundError: Dataset not found`**
→ Make sure `facebook_combined.txt` is in `data/facebook_combined.txt`.

**`SMOTE skipped`**
→ This is non-fatal. Training continues without SMOTE oversampling.

**`RuntimeError: CUDA out of memory`**
→ The code automatically falls back to CPU. No action needed.

**Streamlit port already in use**
→ Run `streamlit run app.py --server.port 8502`

---

## Requirements

- Python 3.9+
- macOS, Linux, or Windows (WSL recommended for Windows)
- 8 GB RAM minimum (16 GB recommended)
- ~5 GB disk space (for virtual environment + model)
- GPU optional (CUDA auto-detected; CPU works fine)
