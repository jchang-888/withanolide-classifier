"""Feature loading, logistic regression and the neural network."""
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch import nn

from common import RESULTS

FEATURE_SETS = {"seqcomp": ["aac", "dpc", "physchem"], "esm2": ["esm2"]}


def load_features():
    """Returns {set name: DataFrame indexed by protein id}. ESM-2 is skipped if absent."""
    loaded = {}
    for name, parts in FEATURE_SETS.items():
        if not all((RESULTS / f"features_{p}.npz").exists() for p in parts):
            continue
        frames = []
        for part in parts:
            z = np.load(RESULTS / f"features_{part}.npz", allow_pickle=False)
            frames.append(pd.DataFrame(z["X"], index=z["ids"]))
        loaded[name] = pd.concat(frames, axis=1)
    return loaded


def logreg(X_train, y_train, X_test):
    scaler = StandardScaler().fit(X_train)
    model = LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000)
    model.fit(scaler.transform(X_train), y_train)
    return model.predict_proba(scaler.transform(X_test))[:, 1]


class MLP(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 32), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def mlp(X_train, y_train, X_test, seed=0, epochs=60):
    torch.manual_seed(seed)
    scaler = StandardScaler().fit(X_train)
    xtr = torch.tensor(scaler.transform(X_train), dtype=torch.float32)
    ytr = torch.tensor(y_train, dtype=torch.float32)
    xte = torch.tensor(scaler.transform(X_test), dtype=torch.float32)

    model = MLP(xtr.shape[1])
    # SM is the rare class, so weight its mistakes by how outnumbered it is.
    pos_weight = torch.tensor((y_train == 0).sum() / max((y_train == 1).sum(), 1), dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    shuffle = torch.Generator().manual_seed(seed)

    for _ in range(epochs):
        model.train()
        for batch in torch.randperm(len(xtr), generator=shuffle).split(64):
            optimiser.zero_grad()
            loss_fn(model(xtr[batch]), ytr[batch]).backward()
            optimiser.step()

    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(xte)).numpy()
