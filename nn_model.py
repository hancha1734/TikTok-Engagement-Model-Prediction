"""Two-branch PyTorch classifier for text + tabular features.

The text branch takes the reduced sentence embeddings (caption, transcript, AI
summary); the tabular branch takes every other feature group. Each branch has
its own hidden layer, the two outputs are concatenated, and a small head
predicts the class. Training uses Adam, weighted cross-entropy (for the
imbalanced reach task), and early stopping on validation macro-F1 from a
creator-grouped validation split carved out of the training set.
"""
import copy

import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit

try:
    import torch
    from torch import nn
    HAVE_TORCH = True
except ImportError:  # the rest of the pipeline still runs without PyTorch
    HAVE_TORCH = False


if HAVE_TORCH:
    class EngagementNet(nn.Module):
        """Two-branch network: text features and tabular features each get a hidden layer, then a shared head."""
        def __init__(self, text_dim, tab_dim, n_classes, hidden=256, dropout=0.3):
            super().__init__()
            # text branch: Linear -> BatchNorm -> ReLU -> Dropout (skipped when there are no text columns)
            self.text = (nn.Sequential(nn.Linear(text_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(),
                                       nn.Dropout(dropout)) if text_dim > 0 else None)
            # tabular branch: the same, with half as many units
            self.tab = (nn.Sequential(nn.Linear(tab_dim, hidden // 2), nn.BatchNorm1d(hidden // 2), nn.ReLU(),
                                      nn.Dropout(dropout)) if tab_dim > 0 else None)
            # the head takes both branch outputs side by side and predicts one logit per class
            fused = (hidden if text_dim > 0 else 0) + (hidden // 2 if tab_dim > 0 else 0)
            self.head = nn.Sequential(nn.Linear(fused, hidden // 2), nn.ReLU(), nn.Dropout(dropout),
                                      nn.Linear(hidden // 2, n_classes))

        def forward(self, x_text, x_tab):
            """Class logits for a batch (softmax is applied in the loss and in predict_proba)."""
            parts = []
            if self.text is not None:
                parts.append(self.text(x_text))
            if self.tab is not None:
                parts.append(self.tab(x_tab))
            return self.head(torch.cat(parts, dim=1))


class TorchClassifier:
    """sklearn-style wrapper: fit(X, y, groups) / predict(X) / predict_proba(X)."""

    def __init__(self, text_idx, hidden=256, dropout=0.3, lr=1e-3, weight_decay=1e-4, batch_size=512,
                 max_epochs=30, patience=4, class_weight=None, seed=42, verbose=True):
        """text_idx: column positions of the text features (FeatureBuilder.slices["text"]); all other
        columns go to the tabular branch. patience = epochs without improvement before early stopping."""
        self.text_idx = np.asarray(text_idx, dtype=int)
        self.hidden, self.dropout, self.lr, self.weight_decay = hidden, dropout, lr, weight_decay
        self.batch_size, self.max_epochs, self.patience = batch_size, max_epochs, patience
        self.class_weight, self.seed, self.verbose = class_weight, seed, verbose

    def _split(self, X):
        """Split a feature matrix into (text, tabular) float32 tensors."""
        tab_idx = np.setdiff1d(np.arange(X.shape[1]), self.text_idx)
        return (torch.from_numpy(np.ascontiguousarray(X[:, self.text_idx], dtype=np.float32)),
                torch.from_numpy(np.ascontiguousarray(X[:, tab_idx], dtype=np.float32)))

    def _logits(self, X):
        """Model outputs for X in evaluation mode (dropout off, BatchNorm uses running statistics)."""
        self.model_.eval()
        xt, xb = self._split(X)
        outs = []
        with torch.no_grad():
            # predict in chunks to keep memory low
            for i in range(0, len(xt), 4096):
                outs.append(self.model_(xt[i:i + 4096], xb[i:i + 4096]))
        return torch.cat(outs)

    def fit(self, X, y, groups):
        """Train with Adam and cross-entropy; keep the epoch with the best validation macro-F1.

        groups (creator ids) keep validation creators separate from training creators."""
        if not HAVE_TORCH:
            raise ImportError("PyTorch is not installed (pip install torch)")
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.classes_ = np.unique(y)
        # class names -> integers 0..k-1
        y_int = np.searchsorted(self.classes_, y)

        # creator-grouped validation split for early stopping
        tr, va = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=self.seed).split(X, y_int, groups))
        xt, xb = self._split(X[tr])
        yt = torch.from_numpy(y_int[tr]).long()

        weight = None
        # balanced class weights: rarer classes count more in the loss (used for the reach task)
        if self.class_weight == "balanced":
            counts = np.bincount(y_int[tr], minlength=len(self.classes_))
            weight = torch.tensor(len(tr) / (len(self.classes_) * np.maximum(counts, 1)), dtype=torch.float32)
        self.model_ = EngagementNet(len(self.text_idx), xb.shape[1], len(self.classes_), self.hidden, self.dropout)
        opt = torch.optim.Adam(self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = nn.CrossEntropyLoss(weight=weight)

        best_f1, best_state, bad, self.history_ = -1.0, None, 0, []
        for epoch in range(self.max_epochs):
            self.model_.train()
            # one pass over the training rows in shuffled mini-batches
            perm = torch.from_numpy(rng.permutation(len(tr)))
            total = 0.0
            for i in range(0, len(tr), self.batch_size):
                b = perm[i:i + self.batch_size]
                if len(b) < 2:  # BatchNorm needs at least 2 rows
                    continue
                opt.zero_grad()
                loss = loss_fn(self.model_(xt[b], xb[b]), yt[b])
                loss.backward()
                opt.step()
                total += loss.item() * len(b)
            # validation macro-F1 after each epoch
            val_pred = self._logits(X[va]).argmax(1).numpy()
            val_f1 = f1_score(y_int[va], val_pred, average="macro")
            self.history_.append({"epoch": epoch + 1, "train_loss": total / len(tr), "val_macro_f1": val_f1})
            if self.verbose:
                print(f"    epoch {epoch + 1:2d}  train loss {total / len(tr):.4f}  val macro-F1 {val_f1:.4f}")
            # early stopping: remember the best weights; stop after `patience` epochs without improvement
            if val_f1 > best_f1 + 1e-4:
                best_f1, best_state, bad = val_f1, copy.deepcopy(self.model_.state_dict()), 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        # restore the best epoch's weights
        self.model_.load_state_dict(best_state)
        self.best_val_f1_ = best_f1
        return self

    def predict_proba(self, X):
        """Class probabilities, columns in the order of self.classes_."""
        return torch.softmax(self._logits(X), dim=1).numpy()

    def predict(self, X):
        """Most likely class for each row."""
        return self.classes_[self.predict_proba(X).argmax(1)]
