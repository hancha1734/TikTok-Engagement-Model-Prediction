# Results summary

Videos: 209502, creators: 1872. Text fields: ['desc', 'text_transcript', 'text_summary']. Text representation: sentence embeddings (all-MiniLM-L6-v2) + PCA.

Train: 168589 videos / 1497 creators; test: 40913 videos / 375 creators.

## Task A engagement level: class balance

```
         share
high    0.3333
low     0.3333
medium  0.3333
```

## Task A engagement level: gradient boosting grouped-CV (top 5)

```
   learning_rate  max_leaf_nodes  min_samples_leaf  l2_regularization    mean     std
0           0.05              31               100                0.0  0.5987  0.0148
1           0.05              31                20                0.0  0.5986  0.0115
2           0.05              63                20                1.0  0.5985  0.0141
3           0.05              31                20                1.0  0.5985  0.0125
4           0.10              63                20                1.0  0.5976  0.0131
```

Task A engagement level: 385 features in groups time (10), format (34), emotion (6), creator (1), history (25), topic (9), hashtag (108), text (192)

Task A engagement level: decision weights {'high': np.float64(1.0), 'low': np.float64(0.75), 'medium': np.float64(1.0)}

## Task A engagement level: test-set model comparison

```
                                                             accuracy  macro_f1  f1_low  f1_medium  f1_high
model                                                                                                      
Majority baseline                                              0.3224    0.1625  0.4876     0.0000   0.0000
TF-IDF + LogReg (text only)                                    0.4295    0.4316  0.4761     0.3870   0.4317
LogReg (tabular)                                               0.4100    0.4035  0.4745     0.3015   0.4344
LogReg (tabular + TF-IDF)                                      0.4438    0.4427  0.5049     0.3583   0.4648
Random Forest (tabular)                                        0.4277    0.4244  0.4816     0.3339   0.4575
LogReg (all feature groups)                                    0.6116    0.6141  0.6833     0.5153   0.6437
Gradient boosting (all feature groups, tuned)                  0.6148    0.6185  0.6854     0.5253   0.6447
Gradient boosting + decision weights                           0.6138    0.6198  0.6697     0.5446   0.6450
Rank regression + tuned cutoffs                                0.6068    0.6143  0.6637     0.5480   0.6312
PyTorch text+tabular net {'hidden': 256, 'dropout': 0.4}       0.6091    0.6134  0.6854     0.5250   0.6298
Average of gradient boosting and PyTorch + decision weights    0.6144    0.6209  0.6712     0.5482   0.6432
```

## Task A engagement level: confusion matrix (gradient boosting)

```
             pred_low  pred_medium  pred_high
true_low         7925         4214       1050
true_medium      2049         8520       3383
true_high         504         4602       8666
```

## Task A engagement level: confusion matrix (PyTorch net)

```
             pred_low  pred_medium  pred_high
true_low         8849         3388        952
true_medium      2916         7831       3205
true_high         869         4663       8240
```

## Task A: feature-group ablation

```
                                      accuracy  macro_f1  delta_macro_f1
config                                                                  
all features                            0.6148    0.6185          0.0000
- time                                  0.6155    0.6191          0.0006
- format                                0.6109    0.6144         -0.0040
- emotion                               0.6155    0.6191          0.0006
- creator                               0.6155    0.6190          0.0005
- history                               0.4739    0.4735         -0.1450
- topic                                 0.6141    0.6175         -0.0010
- hashtag                               0.6118    0.6150         -0.0034
- text                                  0.6111    0.6151         -0.0034
text only                               0.4619    0.4598         -0.1587
metadata only (no text, no hashtags)    0.6057    0.6091         -0.0094
```

## Task A: group permutation importance (test macro-F1 drop)

```
         n_columns  mean_f1_drop     std
group                                   
history         25        0.2303  0.0015
text           192        0.0267  0.0015
format          34        0.0086  0.0003
hashtag        108        0.0058  0.0005
creator          1        0.0004  0.0007
topic            9        0.0003  0.0005
emotion          6        0.0003  0.0005
time            10        0.0001  0.0003
```

## Task A: gradient boosting scores by topic

```
                               n  accuracy  macro_f1
topic                                               
Dance_Music                 4448    0.5852    0.5626
Life_hacks_Personal_growth  6433    0.6053    0.5650
Movies_TV_Books             1548    0.5717    0.5766
Shopping_Products           2332    0.7367    0.5773
Others                      6636    0.5805    0.5811
Lifestyle                   5954    0.5983    0.6037
Cooking_Food                2604    0.6206    0.6124
Sports_Fitness              2079    0.6224    0.6201
Beauty_Fashion              8879    0.6405    0.6350
```

## Task A: error structure

```
                                value
error_rate                     0.3862
share_of_errors_low_high_swap  0.0983
```

## Task A: hashtags with the lowest accuracy (n >= 30 test videos)

```
                        n  accuracy
tag                                
penelopefeatherington  39    0.2564
couples                37    0.2703
kayyyvonne             40    0.2750
icunurse               40    0.2750
nicolacoughlan         39    0.2821
bridgertonnetflix      34    0.3235
hearts                 46    0.3261
fame                   46    0.3261
kingwoodtx             49    0.3265
plants                 58    0.3276
```

## Task A: hashtags with the highest accuracy (n >= 30 test videos)

```
                      n  accuracy
tag                              
shopicons            43       1.0
mustang             108       1.0
sunkissedsummer      44       1.0
daystillchristmas   116       1.0
carcommunity         72       1.0
stagesofchristmas   113       1.0
shoptoysandtots      96       1.0
christmasonabudget  113       1.0
fallfreshness        38       1.0
fypdoesntwork        85       1.0
```

## Task A: label sensitivity to engagement weights (gradient boosting)

```
                                                         weights  same_label_share  cohen_kappa  accuracy  macro_f1
scheme                                                                                                             
equal       {"likes": 1, "comments": 1, "shares": 1, "saves": 1}            1.0000       1.0000    0.6148    0.6185
likes_only  {"likes": 1, "comments": 0, "shares": 0, "saves": 0}            0.9023       0.8534    0.6224    0.6260
no_likes    {"likes": 0, "comments": 1, "shares": 1, "saves": 1}            0.5925       0.3888    0.5602    0.5613
effort      {"likes": 1, "saves": 2, "shares": 3, "comments": 4}            0.8710       0.8065    0.6089    0.6119
```

High-reach threshold (75th percentile of engagement / followers): 0.0120

## Task B reach beyond followers: class balance

```
                 share
follower_driven   0.75
high_reach        0.25
```

## Task B reach beyond followers: gradient boosting grouped-CV (top 5)

```
   learning_rate  max_leaf_nodes  min_samples_leaf  l2_regularization    mean     std
0           0.05              63                20                1.0  0.7800  0.0294
1           0.05              63               100                0.0  0.7798  0.0295
2           0.10              63               100                1.0  0.7797  0.0310
3           0.10              63                20                0.0  0.7795  0.0291
4           0.05              63               100                1.0  0.7795  0.0272
```

Task B reach beyond followers: 383 features in groups time (10), format (34), emotion (6), creator (1), history (25), topic (9), hashtag (106), text (192)

Task B reach beyond followers: decision weights {'follower_driven': np.float64(1.0), 'high_reach': np.float64(0.6)}

## Task B reach beyond followers: test-set model comparison

```
                                                             accuracy  macro_f1  f1_follower_driven  f1_high_reach  recall_high_reach  avg_precision
model                                                                                                                                               
Majority baseline                                              0.7665    0.4339              0.8678         0.0000             0.0000         0.2335
TF-IDF + LogReg (text only)                                    0.7477    0.4902              0.8525         0.1279             0.0792         0.2944
LogReg (tabular)                                               0.7729    0.5156              0.8686         0.1626             0.0944         0.3722
LogReg (tabular + TF-IDF)                                      0.7631    0.5555              0.8593         0.2518             0.1707         0.3637
Random Forest (tabular)                                        0.7844    0.5920              0.8722         0.3117             0.2090         0.4509
LogReg (all feature groups)                                    0.7911    0.7453              0.8533         0.6373             0.7859         0.6988
Gradient boosting (all feature groups, tuned)                  0.8222    0.7694              0.8798         0.6589             0.7353         0.7330
Gradient boosting + decision weights                           0.8438    0.7781              0.8989         0.6573             0.6414         0.7330
Rank regression + tuned cutoffs                                0.8492    0.7762              0.9040         0.6484             0.5955            NaN
PyTorch text+tabular net {'hidden': 128, 'dropout': 0.2}       0.8114    0.7598              0.8711         0.6485             0.7448         0.7133
Average of gradient boosting and PyTorch + decision weights    0.8445    0.7785              0.8994         0.6576             0.6396         0.7333
```

## Task B reach beyond followers: confusion matrix (gradient boosting)

```
                      pred_follower_driven  pred_high_reach
true_follower_driven                 28394             2964
true_high_reach                       3426             6129
```

## Task B reach beyond followers: confusion matrix (PyTorch net)

```
                      pred_follower_driven  pred_high_reach
true_follower_driven                 26080             5278
true_high_reach                       2438             7117
```

## Task B: gradient boosting without follower count or creator history

```
                    value
accuracy           0.6403
macro_f1           0.5737
f1_high_reach      0.4051
recall_high_reach  0.5244
avg_precision      0.3284
```

## Task B: group permutation importance (test macro-F1 drop)

```
         n_columns  mean_f1_drop     std
group                                   
history         25        0.2350  0.0017
creator          1        0.0110  0.0012
format          34        0.0101  0.0009
text           192        0.0093  0.0014
time            10        0.0006  0.0005
emotion          6       -0.0000  0.0005
topic            9       -0.0005  0.0005
hashtag        106       -0.0006  0.0006
```

## Unexpectedness quotient (Yu et al. 2025): share of topic in top 10% per engagement type

```
                                n  top10%_unexpected_likes  top10%_unexpected_comments  top10%_unexpected_shares  top10%_unexpected_saves
topic                                                                                                                                    
Beauty_Fashion              45198                    0.111                       0.104                     0.049                    0.094
Others                      35008                    0.100                       0.118                     0.148                    0.075
Life_hacks_Personal_growth  31760                    0.117                       0.105                     0.127                    0.087
Lifestyle                   27661                    0.098                       0.097                     0.094                    0.079
Dance_Music                 25119                    0.132                       0.073                     0.105                    0.089
Sports_Fitness              12052                    0.107                       0.062                     0.100                    0.083
Cooking_Food                11932                    0.054                       0.097                     0.098                    0.121
Shopping_Products           10396                    0.022                       0.146                     0.079                    0.129
Movies_TV_Books             10376                    0.051                       0.085                     0.107                    0.301
```


Total runtime: 66.1 min
