"""
Baseline models from the first progress report, on the project's original dataset
(social_media_engagement_dataset.csv, a multi-platform social media table; not included here).
The final project switched to the TikTok 200K dataset, so main.py does not use this file.

- kept to document the earlier results.

Steps: load and clean the CSV, keep short-form video posts, print descriptive statistics, then
train a majority baseline, logistic regression and random forest for the same two tasks as main.py
(engagement level and reach beyond followers) with a random 80/20 split.

Run with: /opt/anaconda3/bin/python baseline.py
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# input file and random seed
CSV = "social_media_engagement_dataset.csv"
SEED = 42
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

# load data
df = pd.read_csv(CSV)
print("raw data")
print("shape:", df.shape)
print(df.dtypes, "\n")
print("missing values:\n", df.isna().sum()[df.isna().sum() > 0], "\n(none)" if df.isna().sum().sum() == 0 else "")
print("duplicate rows:", df.duplicated().sum(), "| duplicate Post_IDs:", df.Post_ID.duplicated().sum())

# clean
df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
# strip stray spaces from text categories; turn "True"/"False" strings into 1/0
for c in ["Platform", "Content_Type", "Category", "Sentiment", "Influencer_Tier", "Day_of_Week"]:
    df[c] = df[c].astype(str).str.strip()
for c in ["Has_Media", "Is_Verified"]:
    df[c] = df[c].astype(str).str.lower().map({"true": 1, "false": 0}).astype(int)

df = df.drop_duplicates().dropna()
df = df[(df.Views > 0) & (df.Follower_Count > 0)]  # avoid divide-by-zero

# engineered targets (engagement = likes, shares, comments, saves)
df["Engagement"] = df.Likes + df.Comments + df.Shares + df.Saves
# reach ration = engagement + follower count
df["Reach_Ratio"] = df.Engagement / df.Follower_Count
# simple time features
df["Month"] = df.Timestamp.dt.month
df["Is_Weekend"] = df.Day_of_Week.isin(["Saturday", "Sunday"]).astype(int)

# short-form video filter
short_types = {"Reel", "Short", "Stitch", "Duet"}
mask = df.Content_Type.isin(short_types) | (
    (df.Content_Type == "Video") & df.Platform.isin(["TikTok", "Instagram"])
)
# sv = short-form video posts only
sv = df[mask].copy()
print(f"\nShort-form video rows: {len(sv)} of {len(df)}")

# basics
print("\n short-form video")
print(sv[["Likes", "Comments", "Shares", "Saves", "Views", "Follower_Count",
          "Hashtag_Count", "Content_Length", "Engagement", "Reach_Ratio"]].describe().T.round(2))
print("\nPlatform:\n", sv.Platform.value_counts())
print("\nContent_Type:\n", sv.Content_Type.value_counts())
print("\nSentiment:\n", sv.Sentiment.value_counts())
print("\nMean engagement by platform:\n", sv.groupby("Platform")[["Engagement", "Reach_Ratio"]].mean().round(3))
print("\nMean engagement by hour (top 5):\n", sv.groupby("Hour_of_Day").Engagement.mean().nlargest(5).round(0))
num_corr = sv[["Engagement", "Reach_Ratio", "Follower_Count", "Hashtag_Count", "Content_Length",
               "Hour_of_Day", "Views"]].corr().round(3)
print("\nCorrelations:\n", num_corr)

# features
# model inputs: numeric (scaled), categorical (one-hot) and binary (unchanged) columns
num_feats = ["Hour_of_Day", "Content_Length", "Hashtag_Count", "Follower_Count", "Is_Weekend"]
cat_feats = ["Platform", "Content_Type", "Category", "Sentiment", "Day_of_Week", "Influencer_Tier"]
bin_feats = ["Has_Media", "Is_Verified"]
X = sv[num_feats + cat_feats + bin_feats]

pre = ColumnTransformer([
    ("num", StandardScaler(), num_feats),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_feats),
    ("bin", "passthrough", bin_feats),
])

models = {
    "Majority baseline": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
}


def run_task(name, y, labels):
    """Train and evaluate every model on one target with a stratified 80/20 split; print the scores."""
    print(f"\n{'=' * 60}\n{name}\n{'=' * 60}")
    print("class balance:\n", y.value_counts(normalize=True).round(3))
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    rows = []
    for mname, m in models.items():
        # preprocessing is fit inside the pipeline, on the training split only
        pipe = Pipeline([("pre", pre), ("clf", m)]).fit(Xtr, ytr)
        pred = pipe.predict(Xte)
        rows.append((mname, accuracy_score(yte, pred), f1_score(yte, pred, average="macro")))
        if mname != "Majority baseline":
            print(f"\n{mname} ")
            print(classification_report(yte, pred, labels=labels, zero_division=0))
    print(pd.DataFrame(rows, columns=["model", "accuracy", "macro_f1"]).round(3).to_string(index=False))


# engagement level (tertiles -> balanced classes)
sv["Engagement_Level"] = pd.qcut(sv.Engagement, 3, labels=["low", "medium", "high"])
run_task("engagement level (low/medium/high)", sv.Engagement_Level, ["low", "medium", "high"])

# reach beyond followers (proxy: top 25% reach ratio)
thr = sv.Reach_Ratio.quantile(0.75)
sv["High_Reach"] = np.where(sv.Reach_Ratio >= thr, "high_reach", "follower_driven")
print(f"\nHigh-reach threshold (75th pct reach ratio): {thr:.4f}")
# Follower_Count is in the ratio's denominator
run_task("reach beyond followers (proxy)", sv.High_Reach, ["follower_driven", "high_reach"])
