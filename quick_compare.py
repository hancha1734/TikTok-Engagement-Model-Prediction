"""Quick check of each F1 improvement on a subsample of creators.

Adds the changes one at a time and reports test macro-F1 for both tasks with the
gradient-boosting model, so each change's effect can be seen separately.

Usage:
  python quick_compare.py                     # 500 random creators
  python quick_compare.py --sample-creators 300 --nn
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

import data
import experiments as ex
import features
from features import ALL_GROUPS, FeatureBuilder, compute_embeddings

HERE = os.path.dirname(os.path.abspath(__file__))
# fixed gradient-boosting settings (the best ones from the earlier full run's grid search), so no tuning is needed here
PARAMS = {"A": {"learning_rate": 0.05, "max_leaf_nodes": 31, "min_samples_leaf": 20, "l2_regularization": 0.0},
          "B": {"learning_rate": 0.1, "max_leaf_nodes": 63, "min_samples_leaf": 20, "l2_regularization": 0.0}}


def main():
    """Load data, sample creators, then run each step on both tasks and print a comparison table."""
    p = argparse.ArgumentParser()
    p.add_argument("--sample-creators", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--nn", action="store_true", help="also train the PyTorch net and the HGB+NN ensemble")
    a = p.parse_args()
    t0 = time.time()

    df = data.build_dataset(*data.load_tables(os.path.join(HERE, "data")), verbose=False)
    emb = compute_embeddings(df, df.attrs["text_cols"], os.path.join(HERE, "data", "cache"))
    # keep all videos of a random set of creators, then split train/test by creator as in main.py
    keep = np.random.default_rng(a.seed).choice(df.author_id.unique(), a.sample_creators, replace=False)
    df = df[df.author_id.isin(keep)].reset_index(drop=True)  # row_id still points into the full embeddings
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=a.seed).split(df, groups=df.author_id))
    df_tr, df_te = df.iloc[tr], df.iloc[te]
    print(f"{len(df)} videos, {a.sample_creators} creators; train {len(df_tr)}, test {len(df_te)}")

    y_a = data.engagement_labels(df).to_numpy()
    y_b = data.reach_labels(df)[0].to_numpy()
    # per task: labels, class names, class weighting, positive class
    tasks = {"A": (y_a, data.LEVELS, None, None), "B": (y_b, data.REACH_LABELS, "balanced", "high_reach")}

    # continuous scores behind each label, used by the rank-regression step
    scores = {"A": data.engagement_score(df, data.WEIGHT_SCHEMES["equal"]).to_numpy(), "B": df.Reach_Ratio.to_numpy()}
    # settings that reproduce the setup before each change: no history group, no sound/resolution
    # columns, the base history columns without the extra ones
    old_groups = [g for g in ALL_GROUPS if g != "history"]
    old_cat = {**features.CATEGORICAL, "format": []}
    new_cat = dict(features.CATEGORICAL)
    full_hist = list(features.NUMERIC["history"])
    base_hist = [c for c in full_hist if c not in data.EXTRA_HISTORY]
    # each step adds one change to the step before it
    steps = [  # (name, groups, text columns, categorical columns, history columns, method)
        ("previous setup", old_groups, ["desc", "text_transcript"], old_cat, base_hist, "clf"),
        ("+ GPT summary text", old_groups, None, old_cat, base_hist, "clf"),
        ("+ sound source, resolution", old_groups, None, new_cat, base_hist, "clf"),
        ("+ creator history", ALL_GROUPS, None, new_cat, base_hist, "clf"),
        ("+ macro-F1 decision weights", ALL_GROUPS, None, new_cat, base_hist, "weights"),
        ("+ more creator history", ALL_GROUPS, None, new_cat, full_hist, "weights"),
        ("+ 3-seed average", ALL_GROUPS, None, new_cat, full_hist, "bag"),
        ("rank regression + tuned cutoffs", ALL_GROUPS, None, new_cat, full_hist, "rank"),
    ]
    rows = []
    # the feature definitions are module-level settings in features.py, so each step sets them first
    for name, groups, text_cols, cat, hist, method in steps:
        features.CATEGORICAL.clear()
        features.CATEGORICAL.update(cat)
        features.NUMERIC["history"] = hist
        row = {"step": name}
        for key, (y, labels, cw, pos) in tasks.items():
            fb = FeatureBuilder(groups, emb, text_cols or df.attrs["text_cols"], 64, seed=a.seed)
            g_tr = df_tr.author_id.to_numpy()
            xtr, xte = fb.fit_transform(df_tr, y[tr], g_tr), fb.transform(df_te)
            proba, classes = None, None
            # rank: ordinal regression; weights: decision weights; bag: 3-seed average + weights; clf: plain
            if method == "rank":
                pred = ex.RankRegressor(PARAMS[key], labels, a.seed).fit(xtr, scores[key][tr], y[tr], g_tr).predict(xte)
            else:
                w = 1.0
                if method in ("weights", "bag"):
                    w = ex.hgb_decision_weights(xtr, y[tr], g_tr, PARAMS[key], cw, a.seed)
                if method == "bag":
                    proba, classes = ex.bagged_hgb_proba(xtr, y[tr], xte, PARAMS[key], cw)
                else:
                    clf = ex.make_hgb(PARAMS[key], cw, a.seed).fit(xtr, y[tr])
                    proba, classes = clf.predict_proba(xte), clf.classes_
                proba = proba * w
                pred = classes[proba.argmax(1)]
            m = ex.evaluate(y[te], pred, labels, proba, classes, pos)
            row[f"{key}_macro_f1"] = m["macro_f1"]
            row[f"{key}_accuracy"] = m["accuracy"]
            row["A_f1_medium" if key == "A" else "B_f1_high_reach"] = m["f1_medium" if key == "A" else "f1_high_reach"]
            # optional: PyTorch net and its average with the bagged gradient boosting
            if a.nn and method == "bag":
                from nn_model import TorchClassifier
                nn = TorchClassifier(fb.slices.get("text", []), hidden=256, dropout=0.3, class_weight=cw,
                                     seed=a.seed, verbose=False).fit(xtr, y[tr], g_tr)
                pn = nn.predict_proba(xte)
                for label, pp in [("NN", pn), ("bagged HGB+NN average", (proba / w + pn) / 2 * w)]:
                    mm = ex.evaluate(y[te], classes[pp.argmax(1)], labels, pp, classes, pos)
                    print(f"  task {key} {label:22s} macro-F1 {mm['macro_f1']:.4f}")
        rows.append(row)
        print(f"  {name:32s} A macro-F1 {row['A_macro_f1']:.4f} | B macro-F1 {row['B_macro_f1']:.4f}")
    # restore the full feature definitions
    features.CATEGORICAL.clear()
    features.CATEGORICAL.update(new_cat)
    features.NUMERIC["history"] = full_hist

    res = pd.DataFrame(rows).set_index("step").round(4)
    print("\n" + res.to_string())
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    res.to_csv(os.path.join(HERE, "results", "quick_compare.csv"))
    print(f"\n{(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
