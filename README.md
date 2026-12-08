# Social Media Engagement Prediction (CS4100 final project)

Predicts how much engagement a TikTok video gets, using only information available when it is posted.
Data: [TikTok Creator and Video Engagement (200K)](https://huggingface.co/datasets/lingbow/tiktok-video-engagement-200k),
209,502 videos from 1,872 creators after cleaning. Train and test are split by creator
(1,497 / 375 creators), so no creator appears in both.

## Tasks

- **Task A, engagement level:** low / medium / high thirds of (likes + comments + shares + saves) per play after 30 days.
- **Task B, reach beyond followers:** top 25% of engagement divided by follower count.

Research questions: (a) which feature groups drive engagement, and (b) how much the labels and
scores change when likes, comments, shares and saves are weighted differently.

## Results (full data, test set)

| | Macro-F1, Task A | Macro-F1, Task B |
| --- | --- | --- |
| Majority baseline | 0.163 | 0.434 |
| Best model in the progress report | 0.460 | 0.629 |
| Gradient boosting + decision weights | **0.620** | **0.778** |

Creator history is by far the strongest feature group: removing it drops Task A macro-F1 from 0.619 to 0.474.
Full tables are in `results_full/summary.md`.

## Setup

Python 3 with the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

`sentence-transformers` is needed for the text embeddings; without it the text features fall back to
TF-IDF + truncated SVD and the run prints a warning. If you have several Pythons installed, run with the one
that has it (on the author's machine, `python3.15`).

The first run downloads the three tables from Hugging Face into `data/` and caches the sentence
embeddings in `data/cache/` (about 15 minutes once). Later runs reuse both.

## Running

```
python main.py                                # full run, writes results/ (about 66 min)
python main.py --results-dir results_full     # same, into another folder
python main.py --sample-creators 300 --fast   # end-to-end check on 300 creators, writes results_sample/ (about 4 min)
python quick_compare.py                       # adds each improvement one at a time on 500 creators (about 8 min)
```

Other options: `--fast` (small tuning grid, few epochs), `--skip-nn` (no PyTorch model),
`--no-embed` (TF-IDF instead of embeddings), `--seed`.

## Files

| File | What it does |
| --- | --- |
| `main.py` | Runs every experiment and writes tables and figures to the results folder |
| `data.py` | Loads, cleans and merges the tables; builds labels and the creator profile and history features |
| `features.py` | Builds the feature groups (time, format, emotion, creator, history, topic, hashtag, text) |
| `experiments.py` | Baselines, grouped-CV tuning, decision weights, rank regression, ablation, permutation importance, error analysis, label sensitivity, unexpectedness quotient |
| `nn_model.py` | Two-branch PyTorch model (text branch + tabular branch) |
| `baseline.py` | Older baseline script for the project's original dataset (`social_media_engagement_dataset.csv`, not included); not used by `main.py` |
| `quick_compare.py` | Measures each improvement separately on a creator subsample |

## Leakage safeguards

- Everything learned from data (scalers, PCA, hashtag statistics, decision weights) is fit on training creators only.
- Hashtag target encodings for training rows are computed out-of-fold, grouped by creator.
- Creator-history features use an earlier video only once it is 3 days old (or 30 days for the day-30 feature),
  and only its numbers at that age.
