"""Load, clean and merge the TikTok Creator and Video Engagement (200K) tables,
and build the two prediction targets.

Dataset: https://huggingface.co/datasets/lingbow/tiktok-video-engagement-200k

Task A (engagement level): low / medium / high tertiles of engagement per play,
        where engagement = likes + comments + shares + saves after 30 days.
        `engagement_labels` also builds re-weighted versions of this label for
        the label-sensitivity experiment (research question b).
Task B (reach beyond followers): proxy reach_ratio = engagement / follower count,
        top 25% = "high_reach".
"""
import os
import re
import urllib.request

import numpy as np
import pandas as pd

HF_REPO = "lingbow/tiktok-video-engagement-200k"
HF = f"https://huggingface.co/datasets/{HF_REPO}/resolve/main"  # base URL for direct file downloads

# Column names for the transcript and AI summary differ between dataset versions,
# so take the first name in each list that exists in the videos table
TEXT_CANDIDATES = {
    "transcript": ["transcript", "video_transcript", "voice_to_text", "asr_text", "subtitles", "speech_text"],
    "summary": ["gpt_summary", "ai_summary", "summary", "video_summary", "llm_summary", "content_summary"],
}
HASHTAG_LIST_CANDIDATES = ["hashtags", "hashtag_list", "challenges", "tags"]
EMOTIONS = ["anger", "joy", "surprise", "sadness", "disgust", "fear"]  # the dataset's emotion scores
# numeric columns whose missing values are filled with the column median
FILL_MEDIAN = ["word_count", "emoji_count", "question_count", "hashtag_count", "speaking_rate",
               "created_by_ai", "duration"] + EMOTIONS

# engagement components -> column in engagement_daily
COMPONENTS = {"likes": "like_count", "comments": "comment_count", "shares": "share_count", "saves": "collect_count"}
LEVELS = ["low", "medium", "high"]                  # Task A classes
REACH_LABELS = ["follower_driven", "high_reach"]    # Task B classes

# Weightings; "effort" follows the signaling-theory ordering in Yu et al. (2025)
# a like is the cheapest signal, a comment the most costly
WEIGHT_SCHEMES = {
    "equal": {"likes": 1, "comments": 1, "shares": 1, "saves": 1},
    "likes_only": {"likes": 1, "comments": 0, "shares": 0, "saves": 0},
    "no_likes": {"likes": 0, "comments": 1, "shares": 1, "saves": 1},
    "effort": {"likes": 1, "saves": 2, "shares": 3, "comments": 4},
}


def _load_parquet(name, data_dir):
    """Load one table ("videos", "creator_daily" or "engagement_daily").

    The first run fetches it with Hugging Face `load_dataset(HF_REPO, name)` and saves a
    local parquet copy in data_dir; later runs read that copy, so no re-download is needed.
    """
    path = os.path.join(data_dir, f"{name}.parquet")
    if not os.path.exists(path):
        os.makedirs(data_dir, exist_ok=True)
        print(f"loading {name} from Hugging Face ...")
        try:
            from datasets import load_dataset
            ds = load_dataset(HF_REPO, name)
            split = "train" if "train" in ds else list(ds.keys())[0]  # each table is a single split
            ds[split].to_pandas().to_parquet(path, index=False)
        except ImportError:
            print("  `datasets` not installed (pip install datasets); trying a direct download")
            urllib.request.urlretrieve(f"{HF}/{name}.parquet", path)
    return pd.read_parquet(path)


def load_tables(data_dir):
    """Return (videos, engagement_daily, creator_daily)."""
    return (_load_parquet("videos", data_dir), _load_parquet("engagement_daily", data_dir),
            _load_parquet("creator_daily", data_dir))


def _first_present(columns, candidates):
    """The first name in `candidates` that is a column of the table, or None."""
    return next((c for c in candidates if c in columns), None)


def _as_text(x):
    """Turn a cell that may hold a string, a list/array of strings, or None into one string."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    if isinstance(x, (list, tuple, np.ndarray)):
        return " ".join(_as_text(v) for v in x)
    if isinstance(x, dict):  # e.g. a hashtag stored as {"title": ...}
        return str(x.get("title") or x.get("name") or "")
    return str(x)


def _hashtags(desc, tag_list):
    """Lower-case hashtags from the caption (#word) plus any list column, space-joined."""
    tags = set(t.lower() for t in re.findall(r"#(\w+)", desc))  # every "#word" in the caption
    tags.update(t.lower().lstrip("#") for t in _as_text(tag_list).split() if t)
    return " ".join(sorted(tags))


def _hashable_duplicates(d):
    """Duplicate-row count ignoring columns that hold arrays (parquet list columns)."""
    arr_cols = [c for c in d.columns if d[c].head(1000).map(lambda v: isinstance(v, (list, np.ndarray))).any()]
    return d.drop(columns=arr_cols).duplicated().sum()


def build_dataset(videos, eng, creators, verbose=True):
    """Clean and merge the three tables into one row per video with features and raw counts."""
    if verbose:
        print("raw data")
        for n, d in [("videos", videos), ("engagement_daily", eng), ("creator_daily", creators)]:
            print(f"  {n}: {d.shape}, duplicate rows: {_hashable_duplicates(d)}")
        print("  videos columns:", list(videos.columns))

    # one row per video, with valid timestamps and a creator id
    videos = videos.drop_duplicates("video_id").copy()
    videos["create_time"] = pd.to_datetime(videos["create_time"], errors="coerce")
    videos["create_date"] = pd.to_datetime(videos["create_date"], errors="coerce")
    videos = videos.dropna(subset=["create_time", "create_date", "author_id"])

    # Counters are cumulative, so the last row per video is its final (day-30) value.
    eng = eng.sort_values(["video_id", "days_since_post"])
    final = eng.groupby("video_id").tail(1)[["video_id", "days_since_post", "play_count"] + list(COMPONENTS.values())]

    # Creator profile (followers, following, lifetime likes, video count) on the snapshot date nearest
    # to the posting date. merge_asof needs both tables sorted by date.
    creators = creators.copy()
    creators["date"] = pd.to_datetime(creators["date"])
    creators = creators.dropna(subset=["follower_count"]).sort_values("date")
    v = videos.sort_values("create_date")
    profile = ["follower_count", "following_count", "total_favorited", "video_count"]
    df = pd.merge_asof(v, creators[["author_id", "date"] + profile],
                       left_on="create_date", right_on="date", by="author_id", direction="nearest")
    df = df.merge(final, on="video_id", how="inner")  # attach the day-30 counts

    # engagement per play and per follower need non-zero denominators

    n0 = len(df)
    df = df[(df.play_count > 0) & (df.follower_count > 0)].copy()
    if verbose:
        print(f"rows after merge: {n0}, after dropping zero plays / missing followers: {len(df)}")

    # text fields: caption, transcript, AI summary (empty string when a column is missing)
    df["desc"] = df["desc"].map(_as_text)
    text_cols = ["desc"]
    for name, cands in TEXT_CANDIDATES.items():
        col = _first_present(df.columns, cands)
        df[f"text_{name}"] = df[col].map(_as_text) if col else ""
        if col:
            text_cols.append(f"text_{name}")
        if verbose:
            print(f"  {name} column: {col or 'not found (left empty)'}")
    # hashtags from the caption plus the dataset's hashtag list column, as one space-separated string
    tag_col = _first_present(df.columns, HASHTAG_LIST_CANDIDATES)
    df["hashtags"] = [_hashtags(d, t) for d, t in zip(df.desc, df[tag_col] if tag_col else [None] * len(df))]

    # engineered features
    df["Engagement"] = df[list(COMPONENTS.values())].sum(axis=1)
    df["Engagement_Rate"] = (df.Engagement / df.play_count).clip(upper=1.0)  # clipped for descriptive stats only
    df["Reach_Ratio"] = df.Engagement / df.follower_count  # basis of the Task B label
    df["Hour"] = df.create_time.dt.hour
    # hour on a circle, so 23:00 and 00:00 end up close together
    df["Hour_sin"] = np.sin(2 * np.pi * df.Hour / 24)
    df["Hour_cos"] = np.cos(2 * np.pi * df.Hour / 24)
    df["Day_of_Week"] = df.create_time.dt.day_name()
    df["Is_Weekend"] = df.create_time.dt.dayofweek.ge(5).astype(int)
    df["Desc_Length"] = df.desc.str.len()
    df["Log_Followers"] = np.log1p(df.follower_count)
    df["topic"] = df["topic"].fillna("Others").astype(str) if "topic" in df else "Others"
    # numeric columns: convert to numbers and fill gaps with the median (0 if the column is all missing)
    for c in FILL_MEDIAN:
        df[c] = pd.to_numeric(df[c], errors="coerce") if c in df else np.nan
        df[c] = df[c].fillna(df[c].median() if df[c].notna().any() else 0)
    for c in ["is_ads", "is_english"]:  # 0/1 flags, missing = 0
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0) if c in df else 0

    # sound source and video resolution, rare values collapsed into "other"
    for c, src in [("Music_Source", "music_selected_from"), ("Resolution", "ratio")]:
        vals = df[src].fillna("missing").astype(str) if src in df else pd.Series("missing", index=df.index)
        common = vals.value_counts()
        # keep values seen at least 1,000 times; everything else becomes "other"
        df[c] = vals.where(vals.isin(common[common >= 1000].index), "other")

    add_creator_features(df, eng)  # creator profile + history columns (see below)

    df = df.reset_index(drop=True)
    df["row_id"] = np.arange(len(df))  # positional key used to look up cached text embeddings
    df.attrs["text_cols"] = text_cols  # text fields found in this dataset version
    return df


HISTORY_LAGS = {"early": 3, "final": 30}  # days a past video must be old before its numbers are used
# names of the extra history columns (features.py adds them to the "history" group)
EXTRA_HISTORY_OTHER = ["Hist_Rate_Std", "Hist_Rate_Trend", "Hist_Rate_Last3", "Hist_Topic_Rate", "Hist_Topic_N"]
EXTRA_HISTORY = (["Hist_Likes_Rate", "Hist_Comments_Rate", "Hist_Shares_Rate", "Hist_Saves_Rate",
                  "Hist_Share_Low", "Hist_Share_High"] + EXTRA_HISTORY_OTHER)


def add_creator_features(df, eng, recent=10):
    """Creator profile and creator-history features, all known at posting time (adds columns in place).

    Profile (creator_daily on the posting date): log following count, log lifetime likes, log video count,
    and lifetime likes per video / per follower.

    History (the same creator's earlier videos in this dataset): a past video only counts once it is
    `lag` days old, and only its numbers as of that age are used, so nothing after the posting time leaks in.
      early: day-3 engagement per play and plays per follower of earlier videos (mean of all, and of the
             last `recent` ones), and how many such videos exist
      final: day-30 engagement per play of videos posted at least 30 days earlier
    plus posting cadence: days since the previous video and videos posted in the previous 7 days.
    Extra history (EXTRA_HISTORY): day-3 likes / comments / shares / saves per play separately, the spread
    and recent trend of past engagement, the mean of the last 3 videos, the share of past videos in the
    low and high third of day-3 engagement, and the same numbers restricted to videos with the same topic.
    Videos with no usable history get the median value and a count of 0.
    """
    comps = list(COMPONENTS.values())
    # --- creator profile (counts are logged because they span several orders of magnitude)
    df["Log_Following"] = np.log1p(df.following_count.fillna(0))
    df["Log_Total_Likes"] = np.log1p(df.total_favorited.fillna(0))
    df["Log_Video_Count"] = np.log1p(df.video_count.fillna(0))
    df["Likes_Per_Video"] = df.Log_Total_Likes - df.Log_Video_Count      # log(likes / videos)
    df["Likes_Per_Follower"] = df.Log_Total_Likes - df.Log_Followers     # log(likes / followers)

    # each video's own numbers as of day `lag` (the last daily row at or before that day),
    # in the same row order as df
    snap = {}
    e = eng.sort_values(["video_id", "days_since_post"])
    for name, lag in HISTORY_LAGS.items():
        last = e[e.days_since_post <= lag].groupby("video_id").tail(1).set_index("video_id")
        snap[name] = last.reindex(df.video_id)
    # per video: log engagement per play at day 3, log plays per follower at day 3, and log engagement
    # per play at day 30. Each video's own value is only ever used as history for its LATER videos.
    early_rate = np.log((snap["early"][comps].sum(1) + 1) / (snap["early"].play_count + 1)).to_numpy()
    early_reach = (np.log1p(snap["early"].play_count).to_numpy() - df.Log_Followers.to_numpy())
    final_rate = np.log((df[comps].sum(1) + 1) / (df.play_count + 1)).to_numpy()

    t = df.create_time.to_numpy().astype("datetime64[s]").astype(np.int64) / 86400.0  # posting time in days
    # output arrays, filled creator by creator below
    cols = {c: np.full(len(df), np.nan) for c in
            ["Hist_Rate_Mean", "Hist_Rate_Recent", "Hist_Reach_Mean", "Hist_Reach_Recent", "Hist_Rate_30d",
             "Hist_N", "Hist_N_30d", "Days_Since_Last", "Posts_Prev_7d"]}

    # extra history: each engagement type separately, spread and trend of past results, share of past
    # videos in the low / high third, and the creator's past results on videos with the same topic
    early_play = snap["early"].play_count.to_numpy() + 1
    comp_rate = {f"Hist_{k.title()}_Rate": np.log((snap["early"][c].to_numpy() + 1) / early_play)
                 for k, c in COMPONENTS.items()}
    q1, q2 = np.nanquantile(early_rate, [1 / 3, 2 / 3])
    shares = {"Hist_Share_Low": (early_rate < q1).astype(float), "Hist_Share_High": (early_rate > q2).astype(float)}
    for c in list(comp_rate) + list(shares) + EXTRA_HISTORY_OTHER:
        cols[c] = np.full(len(df), np.nan)

    def window_means(vals, k, recent=recent):
        """For each video, the mean of `vals` over the creator's first k[i] videos (all usable earlier videos)
        and over the last `recent` of those. Uses cumulative sums, so each mean is O(1).
        k[i] = 0 (no usable history) gives NaN, which is filled with the median at the end."""
        v = np.nan_to_num(vals)
        cs = np.concatenate([[0.0], np.cumsum(v)])
        lo = np.maximum(k - recent, 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (cs[k] / k), (cs[k] - cs[lo]) / (k - lo)

    # creator history. idx = row positions of one creator's videos, sorted by posting time
    for _, idx in df.groupby("author_id").indices.items():
        idx = idx[np.argsort(t[idx], kind="stable")]
        ti = t[idx]
        # k3[i] = how many of this creator's videos were posted at least 3 days before video i
        # (their day-3 numbers were known when video i was posted); k30 is the same for 30 days
        k3 = np.searchsorted(ti, ti - HISTORY_LAGS["early"], side="right")
        k30 = np.searchsorted(ti, ti - HISTORY_LAGS["final"], side="right")
        cols["Hist_Rate_Mean"][idx], cols["Hist_Rate_Recent"][idx] = window_means(early_rate[idx], k3)
        cols["Hist_Reach_Mean"][idx], cols["Hist_Reach_Recent"][idx] = window_means(early_reach[idx], k3)
        cols["Hist_Rate_30d"][idx] = window_means(final_rate[idx], k30)[0]
        cols["Hist_N"][idx], cols["Hist_N_30d"][idx] = k3, k30
        # posting cadence: prev[i] = number of videos posted before video i
        prev = np.searchsorted(ti, ti, side="left")
        cols["Days_Since_Last"][idx] = np.where(prev > 0, ti - ti[np.maximum(prev - 1, 0)], np.nan)
        cols["Posts_Prev_7d"][idx] = prev - np.searchsorted(ti, ti - 7, side="left")
        for c, v in {**comp_rate, **shares}.items():
            cols[c][idx] = window_means(v[idx], k3)[0]
        # standard deviation from mean of squares minus squared mean
        mean_sq = window_means(early_rate[idx] ** 2, k3)[0]
        cols["Hist_Rate_Std"][idx] = np.sqrt(np.clip(mean_sq - cols["Hist_Rate_Mean"][idx] ** 2, 0, None))
        cols["Hist_Rate_Trend"][idx] = cols["Hist_Rate_Recent"][idx] - cols["Hist_Rate_Mean"][idx]
        cols["Hist_Rate_Last3"][idx] = window_means(early_rate[idx], k3, recent=3)[1]
    # same-topic history: the same calculation within each (creator, topic) pair
    for _, idx in df.groupby(["author_id", "topic"]).indices.items():
        idx = idx[np.argsort(t[idx], kind="stable")]
        ti = t[idx]
        k3 = np.searchsorted(ti, ti - HISTORY_LAGS["early"], side="right")
        cols["Hist_Topic_Rate"][idx] = window_means(early_rate[idx], k3)[0]
        cols["Hist_Topic_N"][idx] = k3
    # copy into df; division by zero (no history) becomes NaN
    for c, v in cols.items():
        v[~np.isfinite(v)] = np.nan
        df[c] = v
    # log-scale the counts and gaps, which are heavily skewed
    df["Days_Since_Last"] = np.log1p(df.Days_Since_Last.clip(lower=0))
    df["Hist_N"], df["Hist_N_30d"] = np.log1p(df.Hist_N), np.log1p(df.Hist_N_30d)
    df["Hist_Topic_N"] = np.log1p(df.Hist_Topic_N)
    # no usable history -> median value; the Hist_N columns (= 0) tell the model the value is a fill-in
    for c in list(cols) + ["Likes_Per_Video", "Likes_Per_Follower"]:
        df[c] = df[c].fillna(df[c].median())


def describe(df):
    """Print the dataset summary used in the paper's data section."""
    print("\nbasics")
    print("videos:", len(df), "| creators:", df.author_id.nunique(),
          "| posted:", df.create_time.min().date(), "to", df.create_time.max().date())
    cols = ["duration", "hashtag_count", "word_count", "follower_count", "play_count"] + \
        list(COMPONENTS.values()) + ["Engagement", "Engagement_Rate", "Reach_Ratio"]
    print(df[cols].describe(percentiles=[.5, .9, .99]).T.round(3))
    print("\nmedian engagement rate by topic:\n", df.groupby("topic").Engagement_Rate.median().round(4).sort_values())
    print("\nshare of videos with a non-empty transcript / summary:",
          round((df.text_transcript.str.len() > 0).mean(), 3), "/", round((df.text_summary.str.len() > 0).mean(), 3))


def engagement_score(df, weights):
    """Weighted engagement per play. Ranking-based labels, so no clipping is needed."""
    total = sum(w * df[COMPONENTS[k]] for k, w in weights.items())  # e.g. 1*likes + 4*comments + ...
    return total / df.play_count


def engagement_labels(df, weights=None):
    """Low/medium/high tertiles of weighted engagement per play (balanced classes)."""
    score = engagement_score(df, weights or WEIGHT_SCHEMES["equal"])
    # ranking first breaks ties (many videos share the same score), so the three classes are equal in size
    return pd.qcut(score.rank(method="first"), 3, labels=LEVELS).astype(str)


def reach_labels(df, q=0.75):
    """Task B label: "high_reach" for videos at or above the q-quantile of engagement / followers.
    Returns the labels and the threshold."""
    thr = df.Reach_Ratio.quantile(q)
    return pd.Series(np.where(df.Reach_Ratio >= thr, REACH_LABELS[1], REACH_LABELS[0]), index=df.index), thr
