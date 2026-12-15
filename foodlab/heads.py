"""Trainable heads on frozen features, for Task 1 (which ingredients, how many grams).

A head cannot write free text, so the task is recast with a fixed vocabulary:

  presence  Y[n, K]  1 if ingredient k is in meal n          -> multi-label classification
  grams     G[n, K]  grams of ingredient k (0 if absent)     -> regression
  total     M[n]     total meal weight                       -> regression

``Targets`` builds these matrices from the training labels. Each head has
fit(X, targets_fit) and predict(X) -> (probabilities [n, K], grams [n, K], total [n]);
``to_ingredients`` turns that back into the {name: grams} dict the leaderboard scores.
"""
import numpy as np


class Targets:
    """Label matrices over the K most frequent ingredients of the fitting meals."""

    def __init__(self, bench, fit_ids, k=120):
        comps = bench.components[bench.components.component != "deprecated"]
        counts = comps[comps.meal_id.isin(set(fit_ids))].component.value_counts()
        self.vocab = list(counts.index[:k])
        self.index = {n: i for i, n in enumerate(self.vocab)}
        self.bench = bench
        self.coverage = float(counts.iloc[:k].sum() / counts.sum())      # share of labels the vocabulary covers
        self.groups = [bench.names.set_index("component").food_group.get(n, "") for n in self.vocab]

    def matrices(self, ids):
        Y = np.zeros((len(ids), len(self.vocab)), dtype=np.float32)
        G = np.zeros_like(Y)
        for r, m in enumerate(ids):
            for name, grams in self.bench.truth(m).items():
                c = self.index.get(name)
                if c is not None:
                    Y[r, c] = 1.0
                    G[r, c] += grams
        M = self.bench.meals.loc[ids, "total_mass_g"].values.astype(np.float32)
        return Y, G, M


def to_ingredients(vocab, prob, grams, total, threshold=0.35, min_items=1):
    """Head outputs for ONE meal -> {name: grams}.

    Keep ingredients with probability >= threshold (at least ``min_items``), take their
    predicted grams, and rescale so they add up to the predicted total weight.
    """
    keep = np.where(prob >= threshold)[0]
    if len(keep) < min_items:
        keep = np.argsort(-prob)[:min_items]
    g = np.maximum(grams[keep], 0.5)
    g = g * (max(total, 1.0) / g.sum())
    return {vocab[i]: round(float(x), 1) for i, x in zip(keep, g)}


class _Scaled:
    """Shared plumbing: standardise the features with statistics of the fitting meals."""

    def _fit_scaler(self, X):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6

    def _z(self, X):
        return (X - self.mu) / self.sd


class LinearHead(_Scaled):
    """Linear probe: logistic regression per ingredient + ridge regression for grams and total."""
    name = "linear"

    def __init__(self, C=0.05, alpha=100.0):
        self.C, self.alpha = C, alpha

    def fit(self, X, Y, G, M):
        from sklearn.linear_model import LogisticRegression, Ridge
        from sklearn.multiclass import OneVsRestClassifier
        self._fit_scaler(X)
        Z = self._z(X)
        self.cols = np.where(Y.sum(0) > 0)[0]
        self.clf = OneVsRestClassifier(LogisticRegression(C=self.C, max_iter=300)).fit(Z, Y[:, self.cols])
        self.reg = Ridge(alpha=self.alpha).fit(Z, np.log1p(G))            # log target: grams are skewed
        self.tot = Ridge(alpha=self.alpha).fit(Z, np.log1p(M))
        self.k = Y.shape[1]
        return self

    def predict(self, X):
        Z = self._z(X)
        P = np.zeros((len(X), self.k), dtype=np.float32)
        P[:, self.cols] = self.clf.predict_proba(Z)
        return P, np.expm1(self.reg.predict(Z)), np.expm1(self.tot.predict(Z))


class RidgeHead(_Scaled):
    """The fastest linear probe: ridge regression for all three targets, solved in closed form.

    Presence is regressed as 0/1 (a least-squares classifier). Less well calibrated than
    logistic regression, but it fits in a fraction of a second, which makes it the right
    tool for sweeps over many layers and backbones.
    """
    name = "ridge (closed form)"

    def __init__(self, alpha=100.0):
        self.alpha = alpha

    def fit(self, X, Y, G, M):
        self._fit_scaler(X)
        Z = np.hstack([self._z(X), np.ones((len(X), 1), dtype=np.float32)])
        T = np.hstack([Y, np.log1p(G), np.log1p(M)[:, None]])
        A = Z.T @ Z + self.alpha * np.eye(Z.shape[1], dtype=np.float32)
        A[-1, -1] -= self.alpha                                          # do not shrink the intercept
        self.W = np.linalg.solve(A, Z.T @ T)
        self.k = Y.shape[1]
        return self

    def predict(self, X):
        out = np.hstack([self._z(X), np.ones((len(X), 1), dtype=np.float32)]) @ self.W
        return out[:, :self.k].clip(0, 1), np.expm1(out[:, self.k:2 * self.k]), np.expm1(out[:, -1])


class KNNHead(_Scaled):
    """Nearest neighbours: average the labels of the k most similar training meals (cosine)."""
    name = "kNN"

    def __init__(self, k=10):
        self.k = k

    def fit(self, X, Y, G, M):
        self._fit_scaler(X)
        Z = self._z(X)
        self.Z = Z / np.linalg.norm(Z, axis=1, keepdims=True)
        self.Y, self.G, self.M = Y, G, M
        return self

    def predict(self, X):
        Z = self._z(X)
        Z = Z / np.linalg.norm(Z, axis=1, keepdims=True)
        sim = Z @ self.Z.T
        nn = np.argsort(-sim, axis=1)[:, :self.k]
        w = np.take_along_axis(sim, nn, 1).clip(1e-3)[..., None]
        P = (self.Y[nn] * w).sum(1) / w.sum(1)
        # grams: average over the neighbours that contain the ingredient
        G = (self.G[nn] * w).sum(1) / np.maximum((self.Y[nn] * w).sum(1), 1e-6)
        return P, G, (self.M[nn] * w[..., 0]).sum(1) / w[..., 0].sum(1)


class BoostedHead(_Scaled):
    """Gradient-boosted trees for the total weight; presence and grams from a linear probe.

    One tree model per ingredient would mean 120 models, so trees are used where they
    matter most for the leaderboard: the total meal weight. We use scikit-learn's
    HistGradientBoostingRegressor, the same algorithm family as LightGBM. (LightGBM itself
    can freeze on macOS once PyTorch is loaded, because both bring their own OpenMP.)
    """
    name = "linear + boosted trees"

    def __init__(self, n_components=64, **kw):
        self.n_components = n_components
        self.kw = dict(max_iter=300, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=10,
                       l2_regularization=1.0, random_state=0, **kw)

    def fit(self, X, Y, G, M):
        from sklearn.decomposition import PCA
        from sklearn.ensemble import HistGradientBoostingRegressor
        self.linear = LinearHead().fit(X, Y, G, M)
        self._fit_scaler(X)
        self.pca = PCA(self.n_components, random_state=0).fit(self._z(X))  # trees work better on few inputs
        self.gbm = HistGradientBoostingRegressor(**self.kw).fit(self.pca.transform(self._z(X)), np.log1p(M))
        return self

    def predict(self, X):
        P, G, _ = self.linear.predict(X)
        return P, G, np.expm1(self.gbm.predict(self.pca.transform(self._z(X))))


class MLPHead(_Scaled):
    """A small neural network (PyTorch) with one shared hidden layer and three output heads.

    loss = BCE(presence) + Huber(log grams, only where the ingredient is present) + Huber(log total)
    Trains in well under a minute on a laptop CPU.
    """
    name = "MLP (multi-task)"

    def __init__(self, hidden=512, dropout=0.3, epochs=60, lr=1e-3, weight_decay=1e-2, seed=0):
        self.hp = dict(hidden=hidden, dropout=dropout, epochs=epochs, lr=lr, weight_decay=weight_decay, seed=seed)

    def fit(self, X, Y, G, M, verbose=False):
        import torch
        import torch.nn as nn
        hp = self.hp
        torch.manual_seed(hp["seed"])
        self._fit_scaler(X)
        Z = torch.tensor(self._z(X), dtype=torch.float32)
        Yt, Gt, Mt = (torch.tensor(a, dtype=torch.float32) for a in (Y, np.log1p(G), np.log1p(M)))
        k = Y.shape[1]

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.body = nn.Sequential(nn.Dropout(0.1), nn.Linear(Z.shape[1], hp["hidden"]), nn.GELU(),
                                          nn.Dropout(hp["dropout"]))
                self.presence, self.grams, self.total = (nn.Linear(hp["hidden"], k), nn.Linear(hp["hidden"], k),
                                                         nn.Linear(hp["hidden"], 1))

            def forward(self, x):
                h = self.body(x)
                return self.presence(h), self.grams(h), self.total(h).squeeze(-1)

        self.net = Net()
        opt = torch.optim.AdamW(self.net.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=hp["lr"], total_steps=hp["epochs"] * ((len(Z) + 63) // 64))
        bce, huber = nn.BCEWithLogitsLoss(), nn.HuberLoss(reduction="none")
        self.history = []
        for ep in range(hp["epochs"]):
            self.net.train()
            perm, tot = torch.randperm(len(Z)), 0.0
            for i in range(0, len(Z), 64):
                idx = perm[i:i + 64]
                p, g, m = self.net(Z[idx])
                present = Yt[idx]
                loss = bce(p, present) * 10 + (huber(g, Gt[idx]) * present).sum() / present.sum().clamp(min=1) \
                    + huber(m, Mt[idx]).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                tot += loss.item() * len(idx)
            self.history.append(tot / len(Z))
            if verbose and (ep + 1) % 10 == 0:
                print("epoch %3d  loss %.3f" % (ep + 1, self.history[-1]))
        return self

    def predict(self, X):
        import torch
        self.net.eval()
        with torch.no_grad():
            p, g, m = self.net(torch.tensor(self._z(X), dtype=torch.float32))
        return torch.sigmoid(p).numpy(), np.expm1(g.numpy()), np.expm1(m.numpy())


HEADS = {"ridge": RidgeHead, "linear": LinearHead, "knn": KNNHead, "boosted": BoostedHead, "mlp": MLPHead}


def run_head(head, X_fit, X_test, targets, fit_ids, test_ids, scorer, threshold=0.35):
    """Fit a head on the fitting meals, predict the test meals, score with the leaderboard metrics."""
    Y, G, M = targets.matrices(fit_ids)
    head.fit(X_fit, Y, G, M)
    P, Gp, Mp = head.predict(X_test)
    preds = {m: to_ingredients(targets.vocab, P[i], Gp[i], Mp[i], threshold) for i, m in enumerate(test_ids)}
    return scorer.score(preds), preds
