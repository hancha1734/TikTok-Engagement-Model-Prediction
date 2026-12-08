"""Feature construction.

Features are organized into named groups so that the ablation study can drop
one group at a time:

  time     posting hour (sin/cos), weekend flag, day of week
  format   duration, caption length, word/emoji/question/hashtag counts, speaking rate,
           AI-generated flag, ad flag, English flag, sound source, resolution
  emotion  the dataset's six emotion scores
  creator  log follower count on the posting date
  history  creator profile (lifetime likes, video and following counts) and how the creator's
           earlier videos did, using only numbers known when the video was posted
  topic    the dataset's topic label (one-hot)
  hashtag  hashtag target encoding + top-k hashtag indicators (see HashtagEncoder)
  text     sentence embeddings of caption, transcript and AI summary, reduced with PCA
           (falls back to TF-IDF + truncated SVD when sentence-transformers is missing)

Everything that is learned from data (scalers, PCA/SVD, hashtag statistics) is fit on
the training rows only. Hashtag encodings for training rows are computed out-of-fold
(grouped by creator) so a video never sees its own label.
"""
import hashlib
import os
from collections import Counter, defaultdict

import numpy as np
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from data import EXTRA_HISTORY

# feature groups, in the order their columns appear in the matrix
ALL_GROUPS = ["time", "format", "emotion", "creator", "history", "topic", "hashtag", "text"]
# numeric columns of each group (standardized); see data.py for how each one is built
NUMERIC = {
    "time": ["Hour_sin", "Hour_cos", "Is_Weekend"],
    "format": ["duration", "Desc_Length", "word_count", "emoji_count", "question_count", "hashtag_count",
               "speaking_rate", "created_by_ai", "is_ads", "is_english"],
    "emotion": ["anger", "joy", "surprise", "sadness", "disgust", "fear"],
    "creator": ["Log_Followers"],
    "history": ["Log_Following", "Log_Total_Likes", "Log_Video_Count", "Likes_Per_Video", "Likes_Per_Follower",
                "Hist_Rate_Mean", "Hist_Rate_Recent", "Hist_Reach_Mean", "Hist_Reach_Recent", "Hist_Rate_30d",
                "Hist_N", "Hist_N_30d", "Days_Since_Last", "Posts_Prev_7d"] + EXTRA_HISTORY,
}
# categorical columns of each group (one-hot encoded with the categories seen in training)
CATEGORICAL = {"time": ["Day_of_Week"], "format": ["Music_Source", "Resolution"], "topic": ["topic"]}


def compute_embeddings(df, text_cols, cache_dir, model_name="sentence-transformers/all-MiniLM-L6-v2",
                       batch_size=256, max_chars=1000):
    """Sentence embeddings for each text column, cached as .npy files.

    Returns {column: float32 array of shape (len(df), dim)} aligned with df.row_id,
    or None if sentence-transformers is not installed. Embeddings come from a
    pretrained model and are not fit on our labels, so computing them for all rows
    at once does not leak test information.
    """
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("sentence-transformers not installed: text group falls back to TF-IDF + SVD")
        return None
    os.makedirs(cache_dir, exist_ok=True)
    # the cache file name includes a hash of the video ids, so a different set of videos gets its own file
    ids_hash = hashlib.md5("".join(df.video_id.astype(str)).encode()).hexdigest()[:10]
    model, out = None, {}
    for col in text_cols:
        path = os.path.join(cache_dir, f"emb_{col}_{model_name.split('/')[-1]}_{ids_hash}.npy")
        if os.path.exists(path):
            out[col] = np.load(path)
            continue
        # load the model only when at least one column is missing from the cache
        model = model or SentenceTransformer(model_name)
        # long transcripts are cut to max_chars; MiniLM only reads the first ~256 tokens anyway
        texts = df[col].fillna("").str.slice(0, max_chars).tolist()
        print(f"embedding {col} ({len(texts)} texts) ...")
        emb = model.encode(texts, batch_size=batch_size, show_progress_bar=True,
                           convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
        np.save(path, emb)
        out[col] = emb
    return out


class HashtagEncoder:
    """Hashtag features for multi-hashtag videos.

    For every hashtag seen at least `min_count` times in training, we store the
    smoothed share of its videos in each class: (n_class + m * prior) / (n + m).
    A video gets the mean and max of these vectors over its hashtags, the number
    of known hashtags, the mean log training frequency of its hashtags (how common
    or "trendy" they are), and 0/1 indicators for the `top_k` most frequent hashtags.
    """

    def __init__(self, top_k=100, min_count=20, smoothing=20):
        self.top_k, self.min_count, self.smoothing = top_k, min_count, smoothing

    @staticmethod
    def _lists(tags):
        """Space-separated hashtag strings -> list of hashtags per video."""
        return [t.split() if isinstance(t, str) and t else [] for t in tags]

    def _stats(self, lists, y):
        """Smoothed per-class shares for every hashtag seen at least min_count times, plus the class prior.

        Smoothing pulls rare hashtags towards the overall class balance, so a tag seen on 20 videos
        cannot claim an extreme share by chance."""
        prior = np.array([(y == c).mean() for c in self.classes_])
        idx = {c: i for i, c in enumerate(self.classes_)}
        count, by_class = Counter(), defaultdict(lambda: np.zeros(len(self.classes_)))
        for tags, label in zip(lists, y):
            # a hashtag counts once per video
            for t in set(tags):
                count[t] += 1
                by_class[t][idx[label]] += 1
        enc = {t: (by_class[t] + self.smoothing * prior) / (count[t] + self.smoothing)
               for t, n in count.items() if n >= self.min_count}
        return enc, prior

    def fit(self, tags, y):
        """Learn hashtag statistics, frequencies and the top-k vocabulary from training videos."""
        lists, y = self._lists(tags), np.asarray(y)
        self.classes_ = np.unique(y)
        self.enc_, self.prior_ = self._stats(lists, y)
        self.freq_ = Counter(t for tg in lists for t in set(tg))
        self.vocab_ = [t for t, _ in self.freq_.most_common(self.top_k)]
        return self

    def _encode(self, lists, enc, prior):
        """Feature matrix for a list of hashtag lists, using the given statistics."""
        k = len(self.classes_)
        vidx = {t: i for i, t in enumerate(self.vocab_)}
        out = np.zeros((len(lists), 2 * k + 2 + len(self.vocab_)), dtype=np.float32)
        for i, tags in enumerate(lists):
            # videos with no known hashtag get the class prior
            known = [enc[t] for t in tags if t in enc]
            arr = np.vstack(known) if known else prior[None, :]
            # columns: [mean shares | max shares | n known | mean log frequency | top-k indicators]
            out[i, :k], out[i, k:2 * k] = arr.mean(0), arr.max(0)
            out[i, 2 * k] = len(known)
            out[i, 2 * k + 1] = np.mean([np.log1p(self.freq_.get(t, 0)) for t in tags]) if tags else 0.0
            for t in tags:
                if t in vidx:
                    out[i, 2 * k + 2 + vidx[t]] = 1.0
        return out

    def transform(self, tags):
        """Encode new (validation or test) videos with statistics from all training videos."""
        return self._encode(self._lists(tags), self.enc_, self.prior_)

    def fit_transform(self, tags, y, groups, n_splits=5):
        """Fit on all training rows, but encode each training row with statistics from other creators."""
        self.fit(tags, y)
        lists, y = self._lists(tags), np.asarray(y)
        out = self.transform(tags)
        k = len(self.classes_)
        n_splits = min(n_splits, len(np.unique(groups)))
        # overwrite the target-encoded columns of each fold with statistics from the OTHER folds'
        # creators; frequencies and indicators do not use labels, so they are kept as is
        for fit_idx, enc_idx in GroupKFold(n_splits=n_splits).split(lists, y, groups):
            enc, prior = self._stats([lists[i] for i in fit_idx], y[fit_idx])
            out[enc_idx, :2 * k + 1] = self._encode([lists[i] for i in enc_idx], enc, prior)[:, :2 * k + 1]
        return out

    def names(self):
        """Column names, in the same order as the encoded matrix."""
        k = [str(c) for c in self.classes_]
        return ([f"tag_mean_{c}" for c in k] + [f"tag_max_{c}" for c in k] + ["tag_n_known", "tag_log_freq"] +
                [f"tag_is_{t}" for t in self.vocab_])


class FeatureBuilder:
    """Builds a dense float32 matrix from the chosen feature groups.

    Use `fit_transform(df_train, y_train)` then `transform(df_test)`. After fitting,
    `self.slices[group]` gives the column range of each group, which the PyTorch
    model uses to route text columns and tabular columns to separate branches.
    """

    def __init__(self, groups=ALL_GROUPS, embeddings=None, text_cols=("desc",), n_text_components=64,
                 top_k_tags=100, seed=42):
        self.groups = [g for g in ALL_GROUPS if g in groups]
        self.embeddings, self.text_cols = embeddings, list(text_cols)
        self.n_text_components, self.top_k_tags, self.seed = n_text_components, top_k_tags, seed

    def _text(self, df, fit):
        """Text group: each text field reduced to n_text_components columns and standardized.

        With fit=True the PCA (or TF-IDF + SVD) and scaler are fit on these rows and stored on self;
        with fit=False the stored ones are applied."""
        blocks, names = [], []
        for col in self.text_cols:
            if self.embeddings is not None and col in self.embeddings:
                # row_id points at this video's row in the full-dataset embedding array
                x = self.embeddings[col][df.row_id.to_numpy()]
                if fit:
                    # PCA cannot have more components than rows or embedding dimensions
                    n = min(self.n_text_components, x.shape[1], max(1, len(df) - 1))
                    setattr(self, f"red_{col}_", PCA(n_components=n, random_state=self.seed).fit(x))
                z = getattr(self, f"red_{col}_").transform(x)
            else:  # fallback: latent semantic analysis on TF-IDF
                texts = df[col].fillna("").to_numpy()
                if fit:
                    vec = TfidfVectorizer(max_features=20000, min_df=5, ngram_range=(1, 2), sublinear_tf=True)
                    try:
                        tf = vec.fit_transform(texts)
                    except ValueError:  # empty vocabulary (e.g. column is all empty)
                        setattr(self, f"red_{col}_", None)
                        continue
                    # SVD needs fewer components than vocabulary terms
                    n = max(1, min(self.n_text_components, tf.shape[1] - 1))
                    setattr(self, f"red_{col}_", (vec, TruncatedSVD(n_components=n, random_state=self.seed).fit(tf)))
                red = getattr(self, f"red_{col}_")
                if red is None:
                    continue
                z = red[1].transform(red[0].transform(texts))
            if fit:
                setattr(self, f"sc_{col}_", StandardScaler().fit(z))
            blocks.append(getattr(self, f"sc_{col}_").transform(z).astype(np.float32))
            names += [f"{col}_c{i}" for i in range(z.shape[1])]
        return (np.hstack(blocks) if blocks else np.zeros((len(df), 0), np.float32)), names


    def _assemble(self, df, fit, y=None, groups=None):
        """Build the matrix group by group and record each group's column positions in self.slices.

        y and groups (creator ids) are only needed when fitting, for the out-of-fold hashtag encoding."""
        parts, self.names_, self.slices = [], [], {}

        def add(group, x, names):
            """Append a block of columns and record which group they belong to."""
            start = sum(p.shape[1] for p in parts)
            parts.append(x)
            self.names_.extend(names)
            self.slices[group] = self.slices.get(group, []) + list(range(start, start + x.shape[1]))

        # numeric columns are added group by group so each group has its own slice
        for g in self.groups:
            cols = NUMERIC.get(g, [])
            if cols:
                x = df[cols].to_numpy(np.float32)
                if fit:
                    setattr(self, f"num_{g}_", StandardScaler().fit(x))
                add(g, getattr(self, f"num_{g}_").transform(x).astype(np.float32), cols)
            for col in CATEGORICAL.get(g, []):
                if fit:
                    setattr(self, f"cats_{col}_", sorted(df[col].astype(str).unique()))
                cats = getattr(self, f"cats_{col}_")
                vals = df[col].astype(str).to_numpy()
                add(g, np.stack([(vals == c) for c in cats], axis=1).astype(np.float32),
                    [f"{col}={c}" for c in cats])
        if "hashtag" in self.groups:
            if fit:
                self.tags_ = HashtagEncoder(top_k=self.top_k_tags)
                x = self.tags_.fit_transform(df.hashtags.to_numpy(), y, groups)
            else:
                x = self.tags_.transform(df.hashtags.to_numpy())
            add("hashtag", x, self.tags_.names())
        if "text" in self.groups:
            x, names = self._text(df, fit)
            add("text", x, names)
        return np.hstack(parts).astype(np.float32) if parts else np.zeros((len(df), 0), np.float32)

    def fit_transform(self, df, y, groups):
        """Fit every transformation on these (training) rows and return their feature matrix."""
        return self._assemble(df, fit=True, y=np.asarray(y), groups=np.asarray(groups))

    def transform(self, df):
        """Feature matrix for new rows, using the transformations fitted by fit_transform."""
        # _assemble resets names_ and slices; keep the fitted ones (they are identical anyway)
        names, slices = self.names_, self.slices
        x = self._assemble(df, fit=False)
        self.names_, self.slices = names, slices
        return x
