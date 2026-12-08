# Results summary

Videos: 6016, creators: 60. Text fields: ['desc', 'text_transcript', 'text_summary']. Text representation: sentence embeddings (all-MiniLM-L6-v2) + PCA.

Train: 4843 videos / 48 creators; test: 1173 videos / 12 creators.

## Task A engagement level: class balance

```
         share
low     0.3334
medium  0.3333
high    0.3333
```

## Task A engagement level: gradient boosting grouped-CV (top 5)

```
   learning_rate  max_leaf_nodes  min_samples_leaf    mean     std
0            0.1              31                20  0.5343  0.0388
1            0.1              31               100  0.5320  0.0442
```

Task A engagement level: 384 features in groups time (10), format (33), emotion (6), creator (1), history (25), topic (9), hashtag (108), text (192)

Task A engagement level: decision weights {'high': np.float64(1.0), 'low': np.float64(0.9), 'medium': np.float64(1.2)}

## Task A engagement level: test-set model comparison

```
                                               accuracy  macro_f1  f1_low  f1_medium  f1_high
model                                                                                        
Majority baseline                                0.2353    0.1270  0.3810     0.0000   0.0000
TF-IDF + LogReg (text only)                      0.3223    0.3124  0.3552     0.2153   0.3666
LogReg (tabular)                                 0.4135    0.4088  0.3314     0.3829   0.5120
LogReg (tabular + TF-IDF)                        0.3674    0.3665  0.3204     0.3404   0.4386
LogReg (all feature groups)                      0.4109    0.3956  0.2918     0.4155   0.4794
Gradient boosting (all feature groups, tuned)    0.4254    0.4050  0.2891     0.3643   0.5615
Gradient boosting + decision weights             0.4399    0.4186  0.2737     0.4238   0.5583
Rank regression + tuned cutoffs                  0.4101    0.3808  0.2844     0.2710   0.5871
```

## Task A engagement level: confusion matrix (gradient boosting)

```
             pred_low  pred_medium  pred_high
true_low           75          109         92
true_medium       154          192        105
true_high          43          154        249
```

## Task A: feature-group ablation

```
                                      accuracy  macro_f1  delta_macro_f1
config                                                                  
all features                            0.4254    0.4050          0.0000
- time                                  0.4314    0.4166          0.0116
- format                                0.4160    0.4037         -0.0013
- emotion                               0.4263    0.4081          0.0031
- creator                               0.4271    0.4155          0.0105
- history                               0.3478    0.3450         -0.0600
- topic                                 0.4220    0.4062          0.0013
- hashtag                               0.4194    0.4093          0.0044
- text                                  0.3981    0.3906         -0.0144
text only                               0.3402    0.3408         -0.0642
metadata only (no text, no hashtags)    0.4177    0.4049         -0.0001
```

## Task A: group permutation importance (test macro-F1 drop)

```
         n_columns  mean_f1_drop     std
group                                   
history         25        0.0749  0.0099
format          33        0.0016  0.0021
topic            9       -0.0004  0.0005
creator          1       -0.0006  0.0012
text           192       -0.0020  0.0071
time            10       -0.0041  0.0003
hashtag        108       -0.0045  0.0010
emotion          6       -0.0127  0.0012
```

## Task A: gradient boosting scores by topic

```
                              n  accuracy  macro_f1
topic                                              
Sports_Fitness              137    0.2993    0.2518
Others                       91    0.3407    0.3119
Life_hacks_Personal_growth  210    0.4571    0.3817
Dance_Music                 214    0.4860    0.3954
Beauty_Fashion              358    0.3799    0.3983
Cooking_Food                 13    0.4615    0.4554
Movies_TV_Books              77    0.8182    0.4683
Lifestyle                    65    0.5231    0.4735
Shopping_Products             8    0.6250    0.4889
```

## Task A: error structure

```
                                value
error_rate                     0.5601
share_of_errors_low_high_swap  0.2055
```

## Task A: hashtags with the lowest accuracy (n >= 30 test videos)

```
                      n  accuracy
tag                              
gym                  38    0.2368
oilyskin             70    0.2571
bodybuilding         36    0.2778
makeup               36    0.2778
traditionalmarriage  45    0.3111
iykyk                63    0.3492
lifestyle            46    0.3913
guitartok            35    0.4000
music                32    0.4062
guitar               38    0.4211
```

## Task A: hashtags with the highest accuracy (n >= 30 test videos)

```
               n  accuracy
tag                       
booktok       78    0.7692
viral         54    0.8148
bookish       67    0.8507
bookworm      65    0.8615
books         65    0.8615
booklover     65    0.8615
bookclub      52    0.8654
booktoker     67    0.8657
foryoupage    56    0.9107
booktokbooks  47    0.9149
```

## Task A: label sensitivity to engagement weights (gradient boosting)

```
                                                         weights  same_label_share  cohen_kappa  accuracy  macro_f1
scheme                                                                                                             
equal       {"likes": 1, "comments": 1, "shares": 1, "saves": 1}            1.0000       1.0000    0.4254    0.4050
likes_only  {"likes": 1, "comments": 0, "shares": 0, "saves": 0}            0.9109       0.8664    0.4672    0.4525
no_likes    {"likes": 0, "comments": 1, "shares": 1, "saves": 1}            0.5703       0.3555    0.4706    0.4566
effort      {"likes": 1, "saves": 2, "shares": 3, "comments": 4}            0.8807       0.8210    0.4254    0.4029
```

High-reach threshold (75th percentile of engagement / followers): 0.0163

## Task B reach beyond followers: class balance

```
                 share
follower_driven   0.75
high_reach        0.25
```

## Task B reach beyond followers: gradient boosting grouped-CV (top 5)

```
   learning_rate  max_leaf_nodes  min_samples_leaf    mean     std
0            0.1              31               100  0.6637  0.0389
1            0.1              31                20  0.6536  0.0391
```

Task B reach beyond followers: 382 features in groups time (10), format (33), emotion (6), creator (1), history (25), topic (9), hashtag (106), text (192)

Task B reach beyond followers: decision weights {'follower_driven': np.float64(1.0), 'high_reach': np.float64(0.6)}

## Task B reach beyond followers: test-set model comparison

```
                                               accuracy  macro_f1  f1_follower_driven  f1_high_reach  recall_high_reach  avg_precision
model                                                                                                                                 
Majority baseline                                0.6914    0.4088              0.8175         0.0000             0.0000         0.3086
TF-IDF + LogReg (text only)                      0.6846    0.4357              0.8105         0.0609             0.0331         0.3437
LogReg (tabular)                                 0.7170    0.5036              0.8290         0.1782             0.0994         0.5619
LogReg (tabular + TF-IDF)                        0.7195    0.5390              0.8275         0.2506             0.1519         0.5388
LogReg (all feature groups)                      0.6854    0.6511              0.7605         0.5416             0.6022         0.5998
Gradient boosting (all feature groups, tuned)    0.7886    0.7241              0.8575         0.5908             0.4945         0.7125
Gradient boosting + decision weights             0.7903    0.7018              0.8642         0.5393             0.3978         0.7125
Rank regression + tuned cutoffs                  0.7886    0.6792              0.8665         0.4918             0.3315            NaN
```

## Task B reach beyond followers: confusion matrix (gradient boosting)

```
                      pred_follower_driven  pred_high_reach
true_follower_driven                   783               28
true_high_reach                        218              144
```

## Task B: gradient boosting without follower count or creator history

```
                    value
accuracy           0.6223
macro_f1           0.5056
f1_high_reach      0.2653
recall_high_reach  0.2210
avg_precision      0.3276
```

## Task B: group permutation importance (test macro-F1 drop)

```
         n_columns  mean_f1_drop     std
group                                   
history         25        0.2115  0.0186
format          33        0.0150  0.0050
text           192        0.0092  0.0058
hashtag        106        0.0030  0.0042
creator          1        0.0022  0.0022
emotion          6        0.0013  0.0016
topic            9        0.0001  0.0013
time            10        0.0001  0.0011
```

## Unexpectedness quotient (Yu et al. 2025): share of topic in top 10% per engagement type

```
                               n  top10%_unexpected_likes  top10%_unexpected_comments  top10%_unexpected_shares  top10%_unexpected_saves
topic                                                                                                                                   
Beauty_Fashion              1453                    0.093                       0.108                     0.039                    0.147
Life_hacks_Personal_growth  1063                    0.103                       0.080                     0.106                    0.089
Dance_Music                  813                    0.105                       0.084                     0.128                    0.071
Lifestyle                    761                    0.114                       0.088                     0.129                    0.047
Others                       725                    0.113                       0.113                     0.181                    0.073
Sports_Fitness               465                    0.092                       0.067                     0.073                    0.112
Shopping_Products            291                    0.017                       0.134                     0.065                    0.162
Movies_TV_Books              232                    0.190                       0.190                     0.099                    0.091
Cooking_Food                 213                    0.066                       0.141                     0.122                    0.131
```


Total runtime: 1.7 min
