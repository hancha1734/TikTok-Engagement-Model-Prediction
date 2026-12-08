"""
Runs everything and writes tables and figures to a results folder.

Pipeline:
  1. load and clean the data, build features and labels (data.py, features.py)
  2. Task A (engagement level) and Task B (reach beyond followers): baselines,
     tuned gradient boosting, decision weights, rank regression, PyTorch net
  3. Task A analyses: feature-group ablation, permutation importance, error
     analysis, label sensitivity to engagement weights (research question b)
  4. Task B without follower count, permutation importance
  5. unexpectedness quotient by topic (adapted from Yu et al. 2025)

"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit

import data
import experiments as ex
from features import ALL_GROUPS, FeatureBuilder, compute_embeddings
from nn_model import HAVE_TORCH, TorchClassifier

# wide console output so result tables print on one line
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 40)


def parse_args():
    """Command-line options. Paths default to folders next to this file."""
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=os.path.join(here, "data"))
    p.add_argument("--results-dir", default=None,
                   help="default: ./results, or ./results_sample when --sample-creators is set")
    p.add_argument("--sample-creators", type=int, default=None, help="use only this many random creators")
    p.add_argument("--fast", action="store_true", help="small grids and few epochs")
    p.add_argument("--no-embed", action="store_true", help="skip sentence embeddings (TF-IDF + SVD instead)")
    p.add_argument("--skip-nn", action="store_true", help="skip the PyTorch model")
    p.add_argument("--tune-rows", type=int, default=60000, help="max training videos used for grid search")
    p.add_argument("--text-components", type=int, default=64, help="PCA/SVD size per text field")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    if a.results_dir is None:  # keep quick subsample runs from overwriting the full results
        a.results_dir = os.path.join(here, "results_sample" if a.sample_creators else "results")
    return a


class Report:
    """Collects printed tables into results/summary.md."""

    def __init__(self, path):
        self.path, self.parts = path, []

    def table(self, title, frame, floatfmt=4):
        """Print a table (DataFrame or anything printable) and keep it, under a heading, for the summary."""
        text = frame.round(floatfmt).to_string() if isinstance(frame, pd.DataFrame) else str(frame)
        print(f"\n{title}\n{text}")
        self.parts.append(f"## {title}\n\n```\n{text}\n```\n")

    def note(self, text):
        """Print a line of text and keep it for the summary."""
        print(text)
        self.parts.append(text + "\n")

    def save(self):
        """Write everything collected so far to the summary file."""
        with open(self.path, "w") as f:
            f.write("# Results summary\n\n" + "\n".join(self.parts))


def main():
    a = parse_args()
    os.makedirs(a.results_dir, exist_ok=True)
    out = lambda name: os.path.join(a.results_dir, name)  # noqa: E731  (path of a file in the results folder)
    rep = Report(out("summary.md"))
    t0 = time.time()

    # one row per video with features, raw engagement counts and text fields
    df = data.build_dataset(*data.load_tables(a.data_dir))
    text_cols = df.attrs["text_cols"]  # caption, transcript, GPT summary (the ones present in the data)
    # embeddings are computed (and cached) for the full dataset, so a creator subsample reuses the cache
    embeddings = None if a.no_embed else compute_embeddings(df, text_cols, os.path.join(a.data_dir, "cache"))
    if a.sample_creators:
        # keep all videos of a random set of creators (sampling whole creators keeps the grouped split valid)
        keep = np.random.default_rng(a.seed).choice(df.author_id.unique(),
                                                    min(a.sample_creators, df.author_id.nunique()), replace=False)
        df = df[df.author_id.isin(keep)].reset_index(drop=True)  # row_id still indexes the full embeddings
        print(f"sampled {len(keep)} creators -> {len(df)} videos")
    data.describe(df)

    text_mode = "sentence embeddings (all-MiniLM-L6-v2) + PCA" if embeddings else "TF-IDF + truncated SVD"
    rep.note(f"Videos: {len(df)}, creators: {df.author_id.nunique()}. Text fields: {text_cols}. "
             f"Text representation: {text_mode}.")

    def make_builder(groups=ALL_GROUPS):
        """A fresh, unfitted FeatureBuilder for the given feature groups (used for every model and fold)."""
        return FeatureBuilder(groups, embeddings, text_cols, a.text_components, seed=a.seed)

    # creator-grouped train/test split, no creator is in both sets
    tr_idx, te_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=a.seed)
                          .split(df, groups=df.author_id))
    df_tr, df_te = df.iloc[tr_idx], df.iloc[te_idx]
    rep.note(f"Train: {len(df_tr)} videos / {df_tr.author_id.nunique()} creators; "
             f"test: {len(df_te)} videos / {df_te.author_id.nunique()} creators.")

    # gradient boosting search grid
    grid = ({"learning_rate": [0.1], "max_leaf_nodes": [31], "min_samples_leaf": [20, 100]} if a.fast else
            {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [31, 63], "min_samples_leaf": [20, 100],
             "l2_regularization": [0.0, 1.0]})
    # PyTorch settings to try (hidden layer size, dropout)
    nn_grid = [{"hidden": 256, "dropout": 0.3}] if a.fast else \
        [{"hidden": h, "dropout": d} for h in (128, 256) for d in (0.2, 0.4)]
    run_nn = HAVE_TORCH and not a.skip_nn
    if not HAVE_TORCH and not a.skip_nn:
        rep.note("PyTorch not installed: the neural network was skipped (pip install torch).")

    def run_task(key, title, y, labels, score, pos_label=None, class_weight=None):
        """Baselines + tuned gradient boosting + PyTorch model for one target. Returns fitted pieces.

        key: file-name prefix for this task's outputs ("taskA" / "taskB")
        y: label per video; labels: class names in order (low -> high)
        score: the continuous value behind the label, used by the rank-regression model
        pos_label: the positive class of a binary task (enables recall and average precision)
        class_weight: "balanced" for the imbalanced reach task, None otherwise
        """
        print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")
        y = pd.Series(np.asarray(y), index=df.index)
        y_tr, y_te = y.iloc[tr_idx].to_numpy(), y.iloc[te_idx].to_numpy()
        rep.table(f"{title}: class balance", y.value_counts(normalize=True).to_frame("share"))
        rows = []  # one dict of test metrics per model, turned into the comparison table at the end

        def record(name, pred, proba=None, classes=None):
            """Score one model's test predictions and add them to the comparison table."""
            m = ex.evaluate(y_te, pred, labels, proba, classes, pos_label)
            rows.append({"model": name, **m})
            print(f"  {name:45s} acc {m['accuracy']:.4f}  macro-F1 {m['macro_f1']:.4f}")
            return m

        # 1. baselines from the earlier progress reports (raw columns + caption TF-IDF, no feature builder)
        cols = ex.BASE_NUM + ex.BASE_CAT + ["desc"]
        for name, pipe in ex.baseline_models(a.seed, include_rf=not a.fast):
            pipe.fit(df_tr[cols], y_tr)
            record(name, pipe.predict(df_te[cols]), pipe.predict_proba(df_te[cols]), pipe.classes_)

        # 2. grouped-CV tuning of gradient boosting on a creator subsample of the training set
        print(f"\n  tuning gradient boosting ({len(list(ex.ParameterGrid(grid)))} configs, 3 grouped folds)")
        tune_ix = ex.subsample_by_creator(df_tr, a.tune_rows, a.seed)
        best, cv = ex.tune_hgb(df_tr.loc[tune_ix], y.loc[tune_ix], make_builder, grid,
                               class_weight=class_weight, seed=a.seed)
        cv.to_csv(out(f"{key}_hgb_cv.csv"), index=False)
        rep.table(f"{title}: gradient boosting grouped-CV (top 5)", cv.head(5))

        # 3. full feature matrix, fit on train only
        fb = make_builder()
        xtr = fb.fit_transform(df_tr, y_tr, df_tr.author_id.to_numpy())
        xte = fb.transform(df_te)
        rep.note(f"{title}: {xtr.shape[1]} features in groups "
                 + ", ".join(f"{g} ({len(c)})" for g, c in fb.slices.items()))

        # logistic regression and tuned gradient boosting on all feature groups
        lr = LogisticRegression(max_iter=2000, class_weight=class_weight).fit(xtr, y_tr)
        record("LogReg (all feature groups)", lr.predict(xte), lr.predict_proba(xte), lr.classes_)
        hgb = ex.make_hgb(best, class_weight, a.seed).fit(xtr, y_tr)
        p_hgb = hgb.predict_proba(xte)
        record("Gradient boosting (all feature groups, tuned)", hgb.classes_[p_hgb.argmax(1)], p_hgb, hgb.classes_)
        # per-class weights on the probabilities, chosen for macro-F1 on held-out training creators
        w = ex.hgb_decision_weights(xtr, y_tr, df_tr.author_id.to_numpy(), best, class_weight, a.seed)
        rep.note(f"{title}: decision weights {dict(zip(hgb.classes_, w.round(2)))}")
        hgb_pred = hgb.classes_[(p_hgb * w).argmax(1)]  # these predictions feed the error analysis below
        record("Gradient boosting + decision weights", hgb_pred, p_hgb * w, hgb.classes_)
        # ordinal alternative: regress the rank of the underlying score, then cut into classes
        rank = ex.RankRegressor(best, labels, a.seed).fit(xtr, np.asarray(score)[tr_idx], y_tr,
                                                          df_tr.author_id.to_numpy())
        record("Rank regression + tuned cutoffs", rank.predict(xte))

        # 4. PyTorch two-branch model; pick the config with the best validation macro-F1
        nn_pred = None
        if run_nn:
            text_idx = fb.slices.get("text", [])  # columns routed to the text branch
            best_nn, best_cfg = None, None
            for cfg in nn_grid:
                print(f"\n  PyTorch model {cfg}")
                m = TorchClassifier(text_idx, max_epochs=8 if a.fast else 30, class_weight=class_weight,
                                    seed=a.seed, **cfg).fit(xtr, y_tr, df_tr.author_id.to_numpy())
                if best_nn is None or m.best_val_f1_ > best_nn.best_val_f1_:
                    best_nn, best_cfg = m, cfg
            p = best_nn.predict_proba(xte)
            nn_pred = best_nn.classes_[p.argmax(1)]
            record(f"PyTorch text+tabular net {best_cfg}", nn_pred, p, best_nn.classes_)
            # simple ensemble: average the two models' probabilities, then apply the decision weights
            avg = (p_hgb + p) / 2 * w
            record("Average of gradient boosting and PyTorch + decision weights", hgb.classes_[avg.argmax(1)], avg,
                   hgb.classes_)
            ex.save_training_curve(best_nn.history_, out(f"{key}_nn_training_curve.png"))
            pd.DataFrame(best_nn.history_).to_csv(out(f"{key}_nn_history.csv"), index=False)

        # comparison table of every model on the test set
        res = pd.DataFrame(rows).set_index("model")
        res.to_csv(out(f"{key}_model_comparison.csv"))
        show = ["accuracy", "macro_f1"] + [f"f1_{l}" for l in labels] + \
            ([f"recall_{pos_label}", "avg_precision"] if pos_label else [])
        rep.table(f"{title}: test-set model comparison", res[show])

        # confusion matrices (table + heat-map figure) for gradient boosting and the PyTorch net
        for name, pred in [("gradient boosting", hgb_pred), ("PyTorch net", nn_pred)]:
            if pred is not None:
                _, _, _, cm = ex.error_analysis(df_te, y_te, pred, labels)
                ex.save_confusion_matrix(cm, f"{title}\n{name}", out(f"{key}_cm_{name.split()[0].lower()}.png"))
                rep.table(f"{title}: confusion matrix ({name})", cm)
        return dict(y=y, y_tr=y_tr, y_te=y_te, best=best, fb=fb, hgb=hgb, xte=xte, hgb_pred=hgb_pred)

    # Task A
    y_a = data.engagement_labels(df)  # low / medium / high thirds of engagement per play, equal weights
    A = run_task("taskA", "Task A engagement level", y_a, data.LEVELS,
                 data.engagement_score(df, data.WEIGHT_SCHEMES["equal"]))

    # research question a: how much each feature group matters, measured two ways
    # ablation = refit without one group at a time
    print("\n  feature-group ablation (gradient boosting, tuned params)")
    abl = ex.ablation(df_tr, A["y_tr"], df_te, A["y_te"], make_builder, ALL_GROUPS, A["best"], data.LEVELS,
                      None, a.seed)
    abl.to_csv(out("taskA_ablation.csv"), index=False)
    rep.table("Task A: feature-group ablation", abl.set_index("config")[["accuracy", "macro_f1", "delta_macro_f1"]])

    # permutation importance = shuffle one group's columns in the test set, no refitting
    imp = ex.group_permutation_importance(A["hgb"], A["xte"], A["y_te"], A["fb"].slices, seed=a.seed)
    imp.to_csv(out("taskA_group_importance.csv"), index=False)
    rep.table("Task A: group permutation importance (test macro-F1 drop)", imp.set_index("group"))

    # where the model goes wrong: by topic, by type of error, and by hashtag
    by_topic, far, tag_stats, _ = ex.error_analysis(df_te, A["y_te"], A["hgb_pred"], data.LEVELS)
    by_topic.to_csv(out("taskA_errors_by_topic.csv"))
    tag_stats.to_csv(out("taskA_errors_by_hashtag.csv"))
    rep.table("Task A: gradient boosting scores by topic", by_topic)
    rep.table("Task A: error structure", pd.Series(far).to_frame("value"))
    if len(tag_stats):
        rep.table("Task A: hashtags with the lowest accuracy (n >= 30 test videos)", tag_stats.head(10))
        rep.table("Task A: hashtags with the highest accuracy (n >= 30 test videos)", tag_stats.tail(10))

    # label sensitivity (research question b): rebuild the label with each weighting of likes, comments,
    # shares and saves, measure how many labels change, and refit the tuned model on the new label
    print("\n  label sensitivity")
    sens = []
    for scheme, w in data.WEIGHT_SCHEMES.items():
        y_s = data.engagement_labels(df, w)
        agree = ex.label_agreement(y_a, y_s)
        m = ex.fit_eval_groups(df_tr, y_s.iloc[tr_idx].to_numpy(), df_te, y_s.iloc[te_idx].to_numpy(),
                               make_builder, ALL_GROUPS, A["best"], data.LEVELS, None, a.seed)[0]
        sens.append({"scheme": scheme, "weights": json.dumps(w), **agree, "accuracy": m["accuracy"],
                     "macro_f1": m["macro_f1"]})
        print(f"    {scheme:12s} agreement {agree['same_label_share']:.3f}  macro-F1 {m['macro_f1']:.4f}")
    sens = pd.DataFrame(sens).set_index("scheme")
    sens.to_csv(out("taskA_label_sensitivity.csv"))
    rep.table("Task A: label sensitivity to engagement weights (gradient boosting)", sens)

    # Task B
    # top 25% of engagement / followers = "high_reach"; imbalanced, so class weights are balanced
    y_b, thr = data.reach_labels(df)
    rep.note(f"High-reach threshold (75th percentile of engagement / followers): {thr:.4f}")
    B = run_task("taskB", "Task B reach beyond followers", y_b, data.REACH_LABELS, df.Reach_Ratio,
                 pos_label="high_reach",
                 class_weight="balanced")
    # follower count is the denominator of the reach label, so it predicts the label partly by construction;
    # refit without it to see how much is left.
    # history features also use follower count (plays per follower, likes per follower), so drop both groups
    no_creator = [g for g in ALL_GROUPS if g not in ("creator", "history")]
    m = ex.fit_eval_groups(df_tr, B["y_tr"], df_te, B["y_te"], make_builder, no_creator, B["best"],
                           data.REACH_LABELS, "balanced", a.seed, pos_label="high_reach")[0]
    rep.table("Task B: gradient boosting without follower count or creator history",
              pd.Series(m)[["accuracy", "macro_f1", "f1_high_reach", "recall_high_reach",
                            "avg_precision"]].to_frame("value"))
    imp_b = ex.group_permutation_importance(B["hgb"], B["xte"], B["y_te"], B["fb"].slices, seed=a.seed)
    imp_b.to_csv(out("taskB_group_importance.csv"), index=False)
    rep.table("Task B: group permutation importance (test macro-F1 drop)", imp_b.set_index("group"))

    # unexpectedness quotient
    # which topics get more of one engagement type (likes, comments, shares, saves) than expected
    uq = ex.unexpectedness_quotient(df, seed=a.seed)
    uq_topic = ex.unexpectedness_by_topic(df, uq)
    uq_topic.to_csv(out("unexpectedness_by_topic.csv"))
    rep.table("Unexpectedness quotient (Yu et al. 2025): share of topic in top 10% per engagement type", uq_topic)

    rep.note(f"\nTotal runtime: {(time.time() - t0) / 60:.1f} min")
    rep.save()
    print(f"\nresults written to {a.results_dir}")


if __name__ == "__main__":
    main()
