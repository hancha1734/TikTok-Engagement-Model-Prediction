# Results summary

Videos: 34876, creators: 300. Text fields: ['desc', 'text_transcript', 'text_summary']. Text representation: sentence embeddings (all-MiniLM-L6-v2) + PCA.

Train: 27687 videos / 240 creators; test: 7189 videos / 60 creators.

## Task A engagement level: class balance

```
         share
low     0.3334
high    0.3333
medium  0.3333
```

## Task A engagement level: gradient boosting grouped-CV (top 5)

```
   learning_rate  max_leaf_nodes  min_samples_leaf    mean     std
0            0.1              31                20  0.5740  0.0146
1            0.1              31               100  0.5713  0.0171
```

Task A engagement level: 374 features in groups time (10), format (34), emotion (6), creator (1), history (14), topic (9), hashtag (108), text (192)

Task A engagement level: decision weights {'high': np.float64(1.0), 'low': np.float64(0.85), 'medium': np.float64(1.15)}

## Task A engagement level: test-set model comparison

```
                                                             accuracy  macro_f1  f1_low  f1_medium  f1_high
model                                                                                                      
Majority baseline                                              0.3202    0.1617  0.0000     0.0000   0.4851
TF-IDF + LogReg (text only)                                    0.4070    0.4044  0.4587     0.3600   0.3946
LogReg (tabular)                                               0.4034    0.3984  0.4484     0.3075   0.4393
LogReg (tabular + TF-IDF)                                      0.4108    0.4110  0.4498     0.3783   0.4050
LogReg (all feature groups)                                    0.5796    0.5836  0.6262     0.4980   0.6265
Gradient boosting (all feature groups, tuned)                  0.5894    0.5936  0.6392     0.5175   0.6239
Gradient boosting + decision weights                           0.5873    0.5926  0.6164     0.5442   0.6171
PyTorch text+tabular net {'hidden': 256, 'dropout': 0.3}       0.5874    0.5859  0.6527     0.4611   0.6438
Average of gradient boosting and PyTorch + decision weights    0.5915    0.5972  0.6266     0.5404   0.6246
```

## Task A engagement level: confusion matrix (gradient boosting)

```
             pred_low  pred_medium  pred_high
true_low         1301          964        200
true_medium       350         1589        483
true_high         105          865       1332
```

## Task A engagement level: confusion matrix (PyTorch net)

```
             pred_low  pred_medium  pred_high
true_low         1540          628        297
true_medium       560         1076        786
true_high         154          541       1607
```

## Task A: feature-group ablation

```
                                      accuracy  macro_f1  delta_macro_f1
config                                                                  
all features                            0.5894    0.5936          0.0000
- time                                  0.5952    0.5995          0.0059
- format                                0.5952    0.5997          0.0061
- emotion                               0.5906    0.5951          0.0015
- creator                               0.5974    0.6019          0.0083
- history                               0.4223    0.4242         -0.1693
- topic                                 0.5942    0.5989          0.0053
- hashtag                               0.5897    0.5938          0.0003
- text                                  0.5846    0.5880         -0.0056
text only                               0.4223    0.4233         -0.1702
metadata only (no text, no hashtags)    0.5838    0.5869         -0.0066
```

## Task A: group permutation importance (test macro-F1 drop)

```
         n_columns  mean_f1_drop     std
group                                   
history         14        0.2239  0.0036
text           192        0.0188  0.0019
format          34        0.0069  0.0018
hashtag        108        0.0032  0.0010
creator          1        0.0011  0.0001
time            10        0.0006  0.0003
emotion          6       -0.0016  0.0007
topic            9       -0.0017  0.0011
```

## Task A: gradient boosting scores by topic

```
                               n  accuracy  macro_f1
topic                                               
Movies_TV_Books              458    0.5109    0.4691
Shopping_Products            250    0.6200    0.4731
Life_hacks_Personal_growth  1227    0.5672    0.5266
Cooking_Food                 413    0.5569    0.5359
Others                      1021    0.5406    0.5426
Lifestyle                   1124    0.5810    0.5849
Dance_Music                  832    0.6034    0.6068
Sports_Fitness               157    0.6306    0.6281
Beauty_Fashion              1707    0.6450    0.6396
```

## Task A: error structure

```
                                value
error_rate                     0.4127
share_of_errors_low_high_swap  0.1028
```

## Task A: hashtags with the lowest accuracy (n >= 30 test videos)

```
                n  accuracy
tag                        
unionpacific   37    0.2162
trains         60    0.2167
metal          43    0.3023
goals          85    0.3176
goviral       116    0.3448
boyfriend     106    0.3679
bf             90    0.3778
oldmetal63     65    0.3846
love           70    0.3857
couple         77    0.3896
```

## Task A: hashtags with the highest accuracy (n >= 30 test videos)

```
                   n  accuracy
tag                           
lol               31    0.8710
outfitidea        32    0.8750
momoutfit         51    0.8824
falldealsforyou   43    0.8837
flannel           35    0.8857
selflove          35    0.8857
everydayoutfit    64    0.8906
blackfridaydeals  65    0.8923
outfitideas       76    0.8947
comfyoutfits      52    0.9231
```

## Task A: label sensitivity to engagement weights (gradient boosting)

```
                                                         weights  same_label_share  cohen_kappa  accuracy  macro_f1
scheme                                                                                                             
equal       {"likes": 1, "comments": 1, "shares": 1, "saves": 1}            1.0000       1.0000    0.5894    0.5936
likes_only  {"likes": 1, "comments": 0, "shares": 0, "saves": 0}            0.9081       0.8622    0.5992    0.6043
no_likes    {"likes": 0, "comments": 1, "shares": 1, "saves": 1}            0.5952       0.3928    0.4867    0.4874
effort      {"likes": 1, "saves": 2, "shares": 3, "comments": 4}            0.8721       0.8081    0.5787    0.5823
```

High-reach threshold (75th percentile of engagement / followers): 0.0101

## Task B reach beyond followers: class balance

```
                 share
follower_driven   0.75
high_reach        0.25
```

## Task B reach beyond followers: gradient boosting grouped-CV (top 5)

```
   learning_rate  max_leaf_nodes  min_samples_leaf    mean     std
0            0.1              31               100  0.7862  0.0179
1            0.1              31                20  0.7838  0.0199
```

Task B reach beyond followers: 372 features in groups time (10), format (34), emotion (6), creator (1), history (14), topic (9), hashtag (106), text (192)

Task B reach beyond followers: decision weights {'follower_driven': np.float64(1.0), 'high_reach': np.float64(0.6)}

## Task B reach beyond followers: test-set model comparison

```
                                                             accuracy  macro_f1  f1_follower_driven  f1_high_reach  recall_high_reach  avg_precision
model                                                                                                                                               
Majority baseline                                              0.7634    0.4329              0.8658         0.0000             0.0000         0.2366
TF-IDF + LogReg (text only)                                    0.7415    0.4864              0.8484         0.1244             0.0776         0.3054
LogReg (tabular)                                               0.7724    0.5506              0.8663         0.2348             0.1476         0.4029
LogReg (tabular + TF-IDF)                                      0.7669    0.5988              0.8585         0.3391             0.2528         0.4187
LogReg (all feature groups)                                    0.7402    0.6942              0.8128         0.5756             0.7449         0.6362
Gradient boosting (all feature groups, tuned)                  0.7773    0.7187              0.8471         0.5902             0.6778         0.6690
Gradient boosting + decision weights                           0.8057    0.7262              0.8737         0.5786             0.5638         0.6690
PyTorch text+tabular net {'hidden': 256, 'dropout': 0.3}       0.7614    0.7070              0.8333         0.5808             0.6984         0.6323
Average of gradient boosting and PyTorch + decision weights    0.8030    0.7218              0.8721         0.5714             0.5550         0.6608
```

## Task B reach beyond followers: confusion matrix (gradient boosting)

```
                      pred_follower_driven  pred_high_reach
true_follower_driven                  4833              655
true_high_reach                        742              959
```

## Task B reach beyond followers: confusion matrix (PyTorch net)

```
                      pred_follower_driven  pred_high_reach
true_follower_driven                  4286             1202
true_high_reach                        513             1188
```

## Task B: gradient boosting without follower count or creator history

```
                    value
accuracy           0.6439
macro_f1           0.5529
f1_high_reach      0.3512
recall_high_reach  0.4074
avg_precision      0.2927
```

## Task B: group permutation importance (test macro-F1 drop)

```
         n_columns  mean_f1_drop     std
group                                   
history         14        0.1838  0.0058
text           192        0.0086  0.0017
creator          1        0.0048  0.0018
format          34        0.0041  0.0007
emotion          6        0.0004  0.0005
time            10       -0.0004  0.0002
topic            9       -0.0005  0.0003
hashtag        106       -0.0018  0.0011
```

## Unexpectedness quotient (Yu et al. 2025): share of topic in top 10% per engagement type

```
                               n  top10%_unexpected_likes  top10%_unexpected_comments  top10%_unexpected_shares  top10%_unexpected_saves
topic                                                                                                                                   
Beauty_Fashion              7600                    0.103                       0.116                     0.060                    0.070
Others                      5079                    0.128                       0.118                     0.129                    0.079
Life_hacks_Personal_growth  4673                    0.123                       0.117                     0.129                    0.080
Lifestyle                   4553                    0.117                       0.102                     0.106                    0.053
Dance_Music                 3490                    0.140                       0.062                     0.117                    0.049
Movies_TV_Books             3471                    0.046                       0.035                     0.059                    0.350
Cooking_Food                2401                    0.055                       0.080                     0.095                    0.075
Shopping_Products           1978                    0.025                       0.189                     0.087                    0.134
Sports_Fitness              1631                    0.075                       0.057                     0.169                    0.064
```


Total runtime: 3.7 min
