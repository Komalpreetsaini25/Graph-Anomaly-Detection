import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv, GATConv
from torch_geometric.utils import to_undirected

from sklearn.metrics import precision_recall_curve, f1_score
from sklearn.model_selection import train_test_split

try:
    from imblearn.over_sampling import SMOTE
    _SMOTE_AVAILABLE = True
except ImportError:
    _SMOTE_AVAILABLE = False

SEED = 42
EPOCHS = 300
HIDDEN = 64
LATENT = 32
HEADS = 2
DROPOUT = 0.25
LR = 0.01
FOCAL_GAMMA = 3.0




class FocalLoss(nn.Module):
    """
    FL(p) = -(1-p)^gamma * log(p)
    gamma=0 → standard cross-entropy; gamma>0 → harder examples get more weight.
    """

    def __init__(self, gamma=3.0, alpha=None):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, weight=self.alpha, reduction="none")
        pt = torch.exp(-ce)
        return (((1 - pt) ** self.gamma) * ce).mean()




class GraphAnomalyNet(nn.Module):
   

    def __init__(self, in_ch, hidden=HIDDEN, latent=LATENT, heads=HEADS, drop=DROPOUT):
        super().__init__()
        self.sage1 = SAGEConv(in_ch, hidden)
        self.sage2 = SAGEConv(hidden, hidden)
        self.gat = GATConv(hidden, latent, heads=heads, dropout=drop, concat=True)
        self.clf = nn.Sequential(
            nn.Linear(latent * heads, hidden),
            nn.ELU(),
            nn.BatchNorm1d(hidden),
            nn.Dropout(drop),
            nn.Linear(hidden, hidden // 2),
            nn.ELU(),
            nn.Linear(hidden // 2, 2),
        )
        self.bn1 = nn.BatchNorm1d(hidden)
        self.bn2 = nn.BatchNorm1d(hidden)
        self.drop = drop

    def forward(self, x, edge_index):
        h = F.elu(self.bn1(self.sage1(x, edge_index)))
        h = F.dropout(h, p=self.drop, training=self.training)
        h = F.elu(self.bn2(self.sage2(h, edge_index)))
        h = F.dropout(h, p=self.drop, training=self.training)
        h = F.elu(self.gat(h, edge_index))
        return self.clf(h)



def build_pyg_data(G, feat_norm):
    """Build a PyTorch Geometric Data object from a NetworkX graph."""
    edges = np.array(list(G.edges())).T
    edge_index = to_undirected(torch.tensor(edges, dtype=torch.long))
    return Data(
        x=torch.tensor(feat_norm),
        edge_index=edge_index,
        num_nodes=G.number_of_nodes(),
    )


def train_gnn(feat_norm, labels, data_pyg, progress_callback=None):
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    N = len(labels)
    F_DIM = feat_norm.shape[1]

   
    idx_tr, idx_te = train_test_split(
        np.arange(N), test_size=0.2, random_state=SEED, stratify=labels
    )
    train_mask = torch.zeros(N, dtype=torch.bool)
    test_mask = torch.zeros(N, dtype=torch.bool)
    train_mask[idx_tr] = True
    test_mask[idx_te] = True

    
    X_res, y_res = feat_norm[idx_tr], labels[idx_tr]
    if _SMOTE_AVAILABLE:
        try:
            sm = SMOTE(random_state=SEED, k_neighbors=5)
            X_res, y_res = sm.fit_resample(X_res, y_res)
        except Exception:
            pass

   
    cc = np.bincount(labels)
    cw = torch.tensor([1.0 / cc[0], 1.0 / cc[1]], dtype=torch.float32)
    cw = cw / cw.sum() * 2

    model = GraphAnomalyNet(F_DIM, HIDDEN, LATENT, HEADS, DROPOUT).to(device)
    focal = FocalLoss(gamma=FOCAL_GAMMA, alpha=cw.to(device))
    opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-5)

    data_pyg = data_pyg.to(device)
    train_lbl = torch.tensor(labels[idx_tr], dtype=torch.long).to(device)

    train_losses = []
    best_f1, best_state = 0.0, None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        opt.zero_grad()
        logits = model(data_pyg.x, data_pyg.edge_index)
        loss = focal(logits[train_mask], train_lbl)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
        scheduler.step()
        train_losses.append(loss.item())

        f1v = 0.0
        if epoch % 10 == 0:
            model.eval()
            with torch.no_grad():
                probs = F.softmax(model(data_pyg.x, data_pyg.edge_index), 1)[:, 1]
            te_p = probs[test_mask].cpu().numpy()
            te_y = labels[idx_te]
            p_, r_, th_ = precision_recall_curve(te_y, te_p)
            f1s_ = 2 * p_ * r_ / (p_ + r_ + 1e-9)
            bt_ = th_[np.argmax(f1s_)] if np.argmax(f1s_) < len(th_) else 0.5
            f1v = f1_score(te_y, (te_p >= bt_).astype(int), zero_division=0)
            if f1v > best_f1:
                best_f1 = f1v
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if progress_callback:
            progress_callback(epoch, EPOCHS, loss.item(), f1v)

    if best_state:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        gnn_prob_all = (
            F.softmax(model(data_pyg.x, data_pyg.edge_index), 1)[:, 1].cpu().numpy()
        )

    return gnn_prob_all, train_losses
