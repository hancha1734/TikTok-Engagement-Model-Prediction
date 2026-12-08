"""Experiment helpers: evaluation, baselines, grouped-CV tuning, ablation,
feature importance, error analysis, label sensitivity, and the
unexpectedness-quotient analysis adapted from Yu et al
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, QuantileRegressor
from sklearn.metrics import (accuracy_score, average_precision_score, cohen_kappa_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support)
from sklearn.model_selection import GroupKFold, ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data import COMPONENTS

# grid-search parameters that must be passed back to the model as integers
INT_PARAMS = {"max_leaf_nodes", "min_samples_leaf", "max_depth", "max_iter"}


def evaluate(y_true, y_pred, labels, proba=None, classes=None, pos_label=None):
    """Accuracy, macro-F1, per-class precision/recall/F1 and (binary) average precision."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    out = {"accuracy": accuracy_score(y_true, y_pred), "macro_f1": f1_score(y_true, y_pred, average="macro")}
    for lab, pi, ri, fi in zip(labels, p, r, f):
        out[f"f1_{lab}"], out[f"recall_{lab}"], out[f"precision_{lab}"] = fi, ri, pi
    # avg precision summarizes the precision-recall curve of the positive class
    if pos_label is not None and proba is not None:
        col = list(classes).index(pos_label)
        out["avg_precision"] = average_precision_score(y_true == pos_label, proba[:, col])
    return out


def subsample_by_creator(df, max_rows, seed):
    """Keep whole creators (in random order) until about max_rows videos are kept."""
    if max_rows is None or len(df) <= max_rows:
        return df.index.to_numpy()
    rng = np.random.default_rng(seed)
    sizes = df.groupby("author_id").size()
    order = rng.permutation(sizes.index.to_numpy())
    # walk through creators in random order and stop once the running video count passes max_rows
    keep = order[: np.searchsorted(sizes[order].cumsum().to_numpy(), max_rows) + 1]
    return df.index[df.author_id.isin(keep)].to_numpy()


# raw columns used by the baseline models from the earlier progress reports
BASE_NUM = ["Hour", "Is_Weekend", "duration", "hashtag_count", "word_count", "emoji_count", "question_count",
            "speaking_rate", "Desc_Length", "Log_Followers", "anger", "joy", "surprise", "sadness",
            "disgust", "fear", "created_by_ai", "is_ads", "is_english"]
BASE_CAT = ["topic", "Day_of_Week"]


def baseline_models(seed, include_rf=True):
    """The baselines as (name, sklearn Pipeline) pairs.

    Use the raw columns above plus a TF-IDF of the caption, not the FeatureBuilder groups.
    """
    # tabular preprocessing: scale numbers, one-hot encode topic and weekday
    tab = ColumnTransformer([("num", StandardScaler(), BASE_NUM),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), BASE_CAT)])
    tab_text = ColumnTransformer([
        ("num", StandardScaler(), BASE_NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), BASE_CAT),
        ("txt", TfidfVectorizer(max_features=5000, min_df=20, stop_words="english", ngram_range=(1, 2)), "desc"),
    ])
    models = [
        ("Majority baseline", Pipeline([("pre", tab), ("clf", DummyClassifier(strategy="most_frequent"))])),
        ("TF-IDF + LogReg (text only)", Pipeline([
            ("pre", ColumnTransformer([("txt", TfidfVectorizer(max_features=5000, min_df=20, stop_words="english",
                                                               ngram_range=(1, 2)), "desc")])),
            ("clf", LogisticRegression(max_iter=1000))])),
        ("LogReg (tabular)", Pipeline([("pre", tab), ("clf", LogisticRegression(max_iter=1000))])),
        ("LogReg (tabular + TF-IDF)", Pipeline([("pre", tab_text), ("clf", LogisticRegression(max_iter=1000))])),
    ]
    if include_rf:
        models.append(("Random Forest (tabular)", Pipeline([("pre", tab), ("clf", RandomForestClassifier(
            n_estimators=150, min_samples_leaf=5, random_state=seed, n_jobs=-1))])))
    return models


def make_hgb(params, class_weight=None, seed=42):
    """Gradient-boosted trees with early stopping on an internal 10% validation split."""
    return HistGradientBoostingClassifier(max_iter=500, early_stopping=True, validation_fraction=0.1,
                                          n_iter_no_change=20, class_weight=class_weight, random_state=seed,
                                          **params)


def tune_hgb(df_tr, y_tr, make_builder, grid, n_splits=3, class_weight=None, seed=42):
    """Grid search with GroupKFold by creator. Features are rebuilt inside each fold."""
    y_tr, groups = np.asarray(y_tr), df_tr.author_id.to_numpy()
    rows = []
    for fold, (a, b) in enumerate(GroupKFold(n_splits=n_splits).split(df_tr, y_tr, groups)):
        # features are fit on the training folds only, so hashtag and text statistics never see fold b
        fb = make_builder()
        xa = fb.fit_transform(df_tr.iloc[a], y_tr[a], groups[a])
        xb = fb.transform(df_tr.iloc[b])
        for params in ParameterGrid(grid):
            pred = make_hgb(params, class_weight, seed).fit(xa, y_tr[a]).predict(xb)
            rows.append({**params, "fold": fold, "macro_f1": f1_score(y_tr[b], pred, average="macro")})
        print(f"    fold {fold + 1}/{n_splits} done")
    res = pd.DataFrame(rows)
    keys = list(grid)
    # average each setting over the folds and pick the one with the best mean macro-F1
    summary = (res.groupby(keys).macro_f1.agg(["mean", "std"]).reset_index()
               .sort_values("mean", ascending=False).reset_index(drop=True))
    best = {k: (int(v) if k in INT_PARAMS else float(v)) for k, v in summary.iloc[0][keys].items()}
    return best, summary


def fit_decision_weights(proba, y, classes, grid=np.round(np.arange(0.5, 2.51, 0.05), 2), rounds=3):
    """Per-class multipliers on predicted probabilities that maximize macro-F1 on held-out rows.

    The prediction becomes argmax(proba * w). With two classes this is the same as moving the
    decision threshold. The first class keeps weight 1; the others are tuned one at a time.
    """
    classes, y = np.asarray(classes), np.asarray(y)
    w = np.ones(len(classes))
    # macro-F1 of the predictions argmax(proba * w)
    score = lambda w: f1_score(y, classes[(proba * w).argmax(1)], average="macro")  # noqa: E731
    best = score(w)
    # coordinate search: try every grid value for one class at a time, keep any improvement, repeat
    for _ in range(rounds):
        for j in range(1, len(classes)):
            for v in grid:
                trial = w.copy()
                trial[j] = v
                s = score(trial)
                if s > best + 1e-6:
                    best, w = s, trial
    return w


def hgb_decision_weights(xtr, y_tr, groups, params, class_weight=None, seed=42, val_size=0.2):
    """Decision weights fit on a creator-grouped validation split of the training rows."""
    from sklearn.model_selection import GroupShuffleSplit
    y_tr = np.asarray(y_tr)
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=seed).split(xtr, y_tr, groups))
    m = make_hgb(params, class_weight, seed).fit(xtr[a], y_tr[a])
    return fit_decision_weights(m.predict_proba(xtr[b]), y_tr[b], m.classes_)


def tuned_hgb_with_weights(xtr, y_tr, groups, params, class_weight=None, seed=42, val_size=0.2):
    """Decision weights from a validation split, plus a model refit on all training rows."""
    w = hgb_decision_weights(xtr, y_tr, groups, params, class_weight, seed, val_size)
    return make_hgb(params, class_weight, seed).fit(xtr, y_tr), w


def bagged_hgb_proba(xtr, y_tr, xte, params, class_weight=None, seeds=(0, 1, 2)):
    """Average predicted probabilities of gradient-boosted models trained with different random seeds."""
    models = [make_hgb(params, class_weight, s).fit(xtr, y_tr) for s in seeds]
    return np.mean([m.predict_proba(xte) for m in models], axis=0), models[0].classes_


class RankRegressor:
    """Ordinal alternative to the classifier.

    A gradient-boosted regressor predicts the percentile rank of the continuous score behind the label
    (engagement per play, or reach ratio). Its predictions are cut into the ordered classes with cutoffs
    chosen for macro-F1 on a creator-grouped validation split, and the model is then refit on all rows.
    """

    def __init__(self, params, labels, seed=42, val_size=0.2):
        self.params, self.labels, self.seed, self.val_size = params, np.asarray(labels), seed, val_size

    def _model(self):
        """A fresh gradient-boosted regressor with the tuned tree settings."""
        return HistGradientBoostingRegressor(max_iter=500, early_stopping=True, validation_fraction=0.1,
                                             n_iter_no_change=20, random_state=self.seed, **self.params)

    def fit(self, x, score, y, groups):
        """Fit on percentile ranks of `score`; choose class cutoffs on held-out creators; refit on all rows."""
        from itertools import combinations
        from scipy.stats import rankdata
        from sklearn.model_selection import GroupShuffleSplit
        # regress the percentile rank (0-1) rather than the raw score, which is very skewed
        target, y = rankdata(score) / len(score), np.asarray(y)
        a, b = next(GroupShuffleSplit(n_splits=1, test_size=self.val_size, random_state=self.seed)
                    .split(x, y, groups))
        pred = self._model().fit(x[a], target[a]).predict(x[b])
        # candidate cutoffs = the 5th, 6th, ..., 95th percentiles of the validation predictions;
        # try every increasing combination (2 cutoffs for 3 classes, 1 for 2) and keep the best macro-F1
        cands = np.quantile(pred, np.arange(0.05, 0.96, 0.01))
        best = -1.0
        for cuts in combinations(cands, len(self.labels) - 1):
            f = f1_score(y[b], self.labels[np.digitize(pred, cuts)], average="macro")
            if f > best:
                best, self.cuts_ = f, np.array(cuts)
        # final model on all training rows; the cutoffs are kept from the validation step
        self.model_ = self._model().fit(x, target)
        return self

    def predict(self, x):
        """Predicted class = which interval between the cutoffs the predicted rank falls into."""
        return self.labels[np.digitize(self.model_.predict(x), self.cuts_)]


def fit_eval_groups(df_tr, y_tr, df_te, y_te, make_builder, groups, params, labels, class_weight, seed,
                    pos_label=None):
    """Fit a FeatureBuilder restricted to `groups` plus a gradient-boosted model; return metrics and objects."""
    fb = make_builder(groups)
    xtr = fb.fit_transform(df_tr, np.asarray(y_tr), df_tr.author_id.to_numpy())
    xte = fb.transform(df_te)
    clf = make_hgb(params, class_weight, seed).fit(xtr, y_tr)
    proba = clf.predict_proba(xte)
    pred = clf.classes_[proba.argmax(1)]
    return evaluate(y_te, pred, labels, proba, clf.classes_, pos_label), clf, fb, xte, pred



def ablation(df_tr, y_tr, df_te, y_te, make_builder, all_groups, params, labels, class_weight, seed,
             pos_label=None):
    """Drop one feature group at a time (plus text-only and metadata-only runs)."""
    configs = [("all features", all_groups)]
    # one run without each group
    configs += [(f"- {g}", [x for x in all_groups if x != g]) for g in all_groups]
    if "text" in all_groups:
        # plus text alone, and everything except text and hashtags
        configs += [("text only", ["text"]),
                    ("metadata only (no text, no hashtags)", [g for g in all_groups if g not in ("text", "hashtag")])]
    rows = []
    for name, groups in configs:
        m = fit_eval_groups(df_tr, y_tr, df_te, y_te, make_builder, groups, params, labels, class_weight, seed,
                            pos_label)[0]
        rows.append({"config": name, **m})
        print(f"    {name:40s} macro-F1 {m['macro_f1']:.4f}")
    res = pd.DataFrame(rows)
    # change relative to the first row (all features)
    res["delta_macro_f1"] = res.macro_f1 - res.macro_f1.iloc[0]
    return res


def group_permutation_importance(clf, x, y, slices, n_repeats=3, max_rows=20000, seed=42):
    """Drop in test macro-F1 when all columns of a feature group are shuffled together."""
    rng = np.random.default_rng(seed)
    # a random subset of test rows keeps this fast
    if len(x) > max_rows:
        idx = rng.choice(len(x), max_rows, replace=False)
        x, y = x[idx], np.asarray(y)[idx]
    base = f1_score(y, clf.predict(x), average="macro")
    rows = []
    for g, cols in slices.items():
        drops = []
        for _ in range(n_repeats):
            xp = x.copy()
            # shuffle the group's columns together (rows stay intact for every other group)
            xp[:, cols] = xp[rng.permutation(len(xp))][:, cols]
            drops.append(base - f1_score(y, clf.predict(xp), average="macro"))
        rows.append({"group": g, "n_columns": len(cols), "mean_f1_drop": np.mean(drops), "std": np.std(drops)})
    return pd.DataFrame(rows).sort_values("mean_f1_drop", ascending=False)


def error_analysis(df_te, y_te, pred, labels, min_tag_count=30):
    """Per-topic scores, how often errors skip a class (low<->high), and the hashtags with most/fewest errors."""
    d = df_te.assign(y=np.asarray(y_te), pred=np.asarray(pred))
    d["correct"] = d.y == d.pred
    # accuracy and macro-F1 within each topic
    by_topic = d.groupby("topic").agg(n=("correct", "size"), accuracy=("correct", "mean"))
    by_topic["macro_f1"] = [f1_score(g.y, g.pred, average="macro") for _, g in d.groupby("topic")]
    by_topic = by_topic.sort_values("macro_f1")
    wrong = d[~d.correct]
    # share of all errors that are low <-> high (skipping the medium class)
    far = {"error_rate": 1 - d.correct.mean(),
           "share_of_errors_low_high_swap": (wrong.y.isin(["low", "high"]) & wrong.pred.isin(["low", "high"])).mean()
           if len(wrong) else 0.0}
    # one row per (video, hashtag), then accuracy per hashtag used on at least min_tag_count test videos
    tags = d[["hashtags", "correct"]].assign(tag=d.hashtags.str.split()).explode("tag").dropna(subset=["tag"])
    tags = tags[tags.tag != ""]
    tag_stats = tags.groupby("tag").correct.agg(["size", "mean"]).rename(columns={"size": "n", "mean": "accuracy"})
    tag_stats = tag_stats[tag_stats.n >= min_tag_count].sort_values("accuracy")
    cm = pd.DataFrame(confusion_matrix(d.y, d.pred, labels=labels), index=[f"true_{x}" for x in labels],
                      columns=[f"pred_{x}" for x in labels])
    return by_topic, far, tag_stats, cm


def label_agreement(base, other):
    """How similar two labelings are: share of identical labels, and Cohen's kappa (agreement beyond chance)."""
    base, other = np.asarray(base), np.asarray(other)
    return {"same_label_share": (base == other).mean(), "cohen_kappa": cohen_kappa_score(base, other)}


def unexpectedness_quotient(df, sample=20000, quantile=0.9, seed=42):
    """Adapt Yu et al.'s unexpectedness quotient to TikTok.

    For each engagement type, fit a 90th-percentile quantile regression of log(1 + count) on the
    log counts of the other three types and log(1 + plays), on a random sample. The quotient is
    observed / predicted, computed in log space (log1p(observed) - predicted). A positive value
    means the video got more of that engagement type than its other engagement predicts.
    """
    rng = np.random.default_rng(seed)
    # the quantile regressions are fit on a random sample (they are slow), then applied to every video
    idx = rng.choice(len(df), min(sample, len(df)), replace=False)
    logs = {k: np.log1p(df[c].to_numpy(float)) for k, c in COMPONENTS.items()}
    logs["plays"] = np.log1p(df.play_count.to_numpy(float))
    out = pd.DataFrame(index=df.index)
    for k in COMPONENTS:
        # predict this engagement type from the other three and the play count
        x = np.column_stack([logs[o] for o in logs if o != k])
        qr = QuantileRegressor(quantile=quantile, alpha=0.0, solver="highs").fit(x[idx], logs[k][idx])
        # observed minus what a video in the top 10% for this type would be expected to get
        out[f"uq_{k}"] = logs[k] - qr.predict(x)
    return out


def unexpectedness_by_topic(df, uq, top_share=0.10):
    """Share of each topic's videos that fall in the top 10% of each quotient."""
    # True where a video is in the top `top_share` of a quotient
    flags = pd.DataFrame({c: uq[c] >= uq[c].quantile(1 - top_share) for c in uq.columns}, index=df.index)
    res = flags.groupby(df.topic).mean().round(3)
    res.columns = [c.replace("uq_", "top10%_unexpected_") for c in res.columns]
    res.insert(0, "n", df.topic.value_counts())
    return res.sort_values("n", ascending=False)


def save_confusion_matrix(cm, title, path):
    """Save a confusion-matrix heat map: colour = share of each true class, cells show count and share."""
    import matplotlib
    # draw to a file without opening a window
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.5, 4))
    # normalize each row (true class) to shares
    norm = cm.to_numpy() / cm.to_numpy().sum(1, keepdims=True).clip(min=1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    labs = [c.replace("pred_", "") for c in cm.columns]
    ax.set_xticks(range(len(labs)), labs)
    ax.set_yticks(range(len(labs)), labs)
    for i in range(len(labs)):
        for j in range(len(labs)):
            ax.text(j, i, f"{cm.iloc[i, j]}\n({norm[i, j]:.0%})", ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_training_curve(history, path):
    """Save the PyTorch training curve: training loss and validation macro-F1 per epoch."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    h = pd.DataFrame(history)
    fig, ax1 = plt.subplots(figsize=(5, 3.5))
    ax1.plot(h.epoch, h.train_loss, "o-", label="train loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("train loss")
    # second y-axis for validation macro-F1
    ax2 = ax1.twinx()
    ax2.plot(h.epoch, h.val_macro_f1, "s--", color="tab:orange", label="val macro-F1")
    ax2.set_ylabel("validation macro-F1")
    fig.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
