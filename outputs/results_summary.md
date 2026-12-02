## Data cleaning log
```
                   step                                                                                                                                       finding                                                                                                                                                         action
  Names and text values                                                                               0 column name(s) with extra spaces; 0 rows labelled 'Backdoors'                                                                                              nothing to change (text values are always trimmed as a safeguard)
        Infinite values                                                                                                                    0 infinite values in total                                                                                                                                                  nothing to do
         Missing values                                                                                          0 missing cells in train, 0 in test (after step 3.2)                                                             none missing; the imputers stay in the pipeline so the dashboard can still handle gaps in new data
         Target columns                                                                              label has only 0/1 values; label and attack_cat consistent: True                                                                                                                                                     kept as is
    Categorical columns levels: proto=133 (128 rarer than 1%), service=13 (7 rarer than 1%), state=9 (5 rarer than 1%); rows with '-': {'service': 94168, 'state': 0}                          kept '-' as its own category (it means 'not used'); rare levels are grouped and unseen test levels are handled by the one-hot encoder
             Duplicates                                                       82,984 exact duplicate training rows (47.3%); 25.3% of test rows also occur in training removed exact duplicates from the TRAINING data only (identical rows in different cross-validation folds would inflate scores); the test set is left untouched
       Conflicting rows                                                                                   518 rows share identical features but have different labels                                                                                                           kept and reported (cannot tell which label is right)
      Skew and outliers                                                                                26 of 31 numeric features are strongly skewed (|skewness| > 2)                 no rows deleted (extreme traffic values are often the attacks themselves); signed log transform for linear models, tree models need no scaling
Identifiers and leakage                             'id' is an identifier, 'attack_cat' is label-derived; single-feature screen flagged 0 feature(s) with AUC >= 0.98                                                                           dropped 'id' and 'attack_cat' from the inputs; no feature alone gives the label away
```

## Binary model comparison
```
              model  cv_f1  val_f1  test_accuracy  test_precision  test_recall  test_f1  test_macro_f1  test_roc_auc  test_pr_auc  test_fpr  test_tn  test_fp  test_fn  test_tp  ms_per_1000_rows  total_seconds
      Random Forest 0.9133  0.9199         0.8562          0.8027       0.9796   0.8824         0.8487        0.9792       0.9846    0.2950    26086    10914      925    44407            5.1162        69.1433
            XGBoost 0.9131  0.9220         0.8607          0.8099       0.9760   0.8852         0.8540        0.9792       0.9850    0.2807    26614    10386     1086    44246            3.9969        29.5166
           LightGBM 0.9116  0.9196         0.8630          0.8131       0.9754   0.8869         0.8566        0.9796       0.9853    0.2747    26836    10164     1113    44219            7.3533        21.5035
      Decision Tree 0.9044  0.9069         0.8410          0.7854       0.9786   0.8714         0.8316        0.9694       0.9725    0.3276    24880    12120      970    44362            2.0271         5.5062
Logistic Regression 0.8829  0.8802         0.8010          0.7460       0.9682   0.8427         0.7860        0.9193       0.9317    0.4038    22060    14940     1443    43889            2.5183        18.3023
         Linear SVM 0.8787  0.8762         0.7996          0.7471       0.9614   0.8409         0.7852        0.9101       0.9176    0.3986    22250    14750     1748    43584            2.8772        61.1190
```

## Multiclass comparison
```
              model  val_macro_f1  test_accuracy  test_macro_f1  test_weighted_f1  test_macro_recall  ms_per_1000_rows  seconds
           LightGBM        0.6598         0.7099         0.4989            0.7532             0.5557           63.9360  19.3841
      Random Forest        0.6586         0.6834         0.5077            0.7366             0.6205            7.7805   6.0000
            XGBoost        0.6522         0.6730         0.4941            0.7280             0.6260           11.1118  14.9637
      Decision Tree        0.5868         0.6574         0.4567            0.7134             0.5970            2.0855   2.3256
Logistic Regression        0.4355         0.5829         0.3291            0.6530             0.5431            2.6226  16.9408
```

## Multiclass per class
```
      category  precision  recall  f1-score  support  train_rows  low_support
      Analysis     0.0413  0.1226    0.0617    677.0         374         True
      Backdoor     0.0430  0.3585    0.0767    583.0         371         True
           DoS     0.2919  0.2372    0.2617   4089.0        2226        False
      Exploits     0.7507  0.6250    0.6821  11132.0       14856        False
       Fuzzers     0.2763  0.6811    0.3932   6062.0       10644        False
       Generic     0.9966  0.9744    0.9853  18871.0        1272        False
        Normal     0.9709  0.6649    0.7893  37000.0       39115        False
Reconnaissance     0.8413  0.8129    0.8269   3496.0        4190        False
     Shellcode     0.3427  0.6481    0.4483    378.0         743        False
         Worms     0.5000  0.4318    0.4634     44.0          94         True
```

## Feature selection
```
                        feature_set  n_features  cv_f1_mean  cv_f1_std  val_f1  test_f1  test_recall  test_fpr  test_pr_auc  ms_per_1000_rows
                       All features          52      0.9143     0.0011  0.9199   0.8824       0.9796    0.2950       0.9846            5.9877
        Mutual information (top 20)          20      0.9105     0.0006  0.9153   0.8821       0.9800    0.2963       0.9817            5.5336
    RFE with decision tree (top 20)          20      0.9141     0.0008  0.9189   0.8855       0.9780    0.2830       0.9838            5.2011
Model-based (random forest, median)          26      0.9129     0.0012  0.9167   0.8853       0.9780    0.2836       0.9836            8.4954
```

## Held-out attack category
```
held_out_category  test_rows  detected_when_seen  detected_when_unseen  benign_fpr_of_that_model    drop
         Analysis        677              1.0000                0.9970                    0.2695  0.0030
         Backdoor        583              0.9983                0.9983                    0.2939  0.0000
              DoS       4089              0.9961                0.9924                    0.2953  0.0037
         Exploits      11132              0.9889                0.9757                    0.3165  0.0132
          Fuzzers       6062              0.8771                0.3425                    0.0942  0.5346
          Generic      18871              0.9996                0.9997                    0.2981 -0.0001
   Reconnaissance       3496              0.9954                0.8504                    0.3050  0.1450
        Shellcode        378              0.9577                0.9312                    0.2896  0.0265
            Worms         44              1.0000                1.0000                    0.2942  0.0000
```

## False-positive comparison
```
              model  fpr_at_0.5  recall_at_0.5  tuned_threshold  fpr_tuned  recall_tuned  false_positives_tuned
      Decision Tree      0.3276         0.9786           0.7178     0.0886        0.9097                   3278
Logistic Regression      0.4038         0.9682           0.8600     0.1401        0.7842                   5185
      Random Forest      0.2950         0.9796           0.6682     0.1406        0.9438                   5202
         Linear SVM      0.3986         0.9614           0.8503     0.1486        0.7805                   5499
           LightGBM      0.2747         0.9754           0.6895     0.1568        0.9466                   5800
            XGBoost      0.2807         0.9760           0.6767     0.1600        0.9468                   5920
```

## SHAP global importance (top 15)
```
    feature  mean_abs_shap
     ackdat         0.0473
     tcprtt         0.0471
     synack         0.0370
      dload         0.0325
bytes_ratio         0.0285
      dmean         0.0226
       rate         0.0225
 pkts_ratio         0.0211
     sbytes         0.0202
     dbytes         0.0182
      sload         0.0178
total_bytes         0.0170
     dinpkt         0.0163
     sinpkt         0.0145
        dur         0.0127
```

## Chosen threshold
final model = Random Forest, threshold = 0.668 (validation FPR <= 5%)