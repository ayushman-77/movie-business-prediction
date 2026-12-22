# Model Evaluation & Ablation Report

## Comparison Charts
![regression_model_comparison](charts/regression_model_comparison.png)
![classification_model_comparison](charts/classification_model_comparison.png)
![tier_comparison](charts/tier_comparison.png)
![ablation_comparison](charts/ablation_comparison.png)
![kmeans_clusters](charts/kmeans_clusters.png)

### Full Non-Hindi Revenue Regression (log1p, n_train=424, n_test=106)
| Model | rmse_log | mae_log | r2_log | mdape_pct |
| :--- | ---: | ---: | ---: | ---: |
| poly_ridge | 4.3981 | 3.3645 | 0.3419 | 300.75 |
| svr_linear | 2.944 | 1.7511 | 0.7051 | 90.57 |
| svr_poly | 5.582 | 4.424 | -0.0601 | 1924.07 |
| svr_rbf | 5.4445 | 4.308 | -0.0086 | 2058.96 |
| mlp | 3.5789 | 2.7274 | 0.5642 | 360.23 |
| knn | 5.9672 | 4.6965 | -0.2115 | 1413.41 |
| decision_tree | 3.1596 | 2.0473 | 0.6603 | 94.88 |
| ridge | 3.0446 | 2.1662 | 0.6846 | 96.81 |
| elastic_net | 3.0975 | 2.216 | 0.6736 | 95.19 |
| random_forest | 3.2147 | 2.2151 | 0.6484 | 97.19 |
| extra_trees | 3.6807 | 2.5461 | 0.5391 | 97.97 |
| hist_gbr | 3.2667 | 2.2441 | 0.6369 | 99.81 |
| xgboost | 3.469 | 2.4745 | 0.5906 | 98.6 |
| stacking | 2.9583 | 2.092 | 0.7022 | 96.56 |
| ensemble | 3.4527 | 2.6011 | 0.5944 | 259.89 |

### Full Non-Hindi Revenue by Language Tier (Primary Ensemble)
| Model | rmse_log | mae_log | r2_log | mdape_pct | n_test |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Tier_1_South | 3.1528 | 2.1915 | 0.7049 | 137.35 | 76 |
| Tier_2_Mid | 2.4456 | 1.8168 | 0.6653 | 88.88 | 21 |
| Tier_3_Niche | 2.2763 | 1.8941 | 0.6879 | 85.01 | 9 |

### Full Non-Hindi Rating Regression (votes>=10, n_train=1060, n_test=265)
| Model | rmse | mae | r2 | spearman_r |
| :--- | ---: | ---: | ---: | ---: |
| poly_ridge | 1.118 | 0.8866 | -0.3844 | 0.1454 |
| svr_linear | 0.9506 | 0.7168 | -0.0009 | 0.2242 |
| svr_poly | 1.1271 | 0.8822 | -0.407 | 0.0786 |
| svr_rbf | 1.0478 | 0.8093 | -0.216 | 0.1986 |
| mlp | 1.0672 | 0.8436 | -0.2615 | 0.1805 |
| knn | 0.9998 | 0.7809 | -0.1071 | 0.1593 |
| decision_tree | 1.044 | 0.8166 | -0.2073 | 0.0923 |
| ridge | 0.951 | 0.7346 | -0.0018 | 0.2281 |
| elastic_net | 0.9419 | 0.7333 | 0.0173 | 0.2275 |
| random_forest | 0.9941 | 0.77 | -0.0946 | 0.212 |
| extra_trees | 1.035 | 0.8193 | -0.1865 | 0.1575 |
| hist_gbr | 1.0201 | 0.8069 | -0.1526 | 0.1843 |
| xgboost | 1.0277 | 0.8111 | -0.17 | 0.2142 |
| stacking | 0.949 | 0.7391 | 0.0025 | 0.2278 |
| ensemble | 0.9672 | 0.7543 | -0.0362 | 0.2374 |

### Full Non-Hindi Rating by Language Tier (Primary Ensemble)
| Model | rmse | mae | r2 | spearman_r | n_test |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Tier_1_South | 0.9554 | 0.743 | -0.0013 | 0.2241 | 257 |
| Tier_2_Mid | 0.6866 | 0.5597 | -0.1132 | -0.2 | 6 |
| Tier_3_Niche | 0.7898 | 0.7831 | 0.2911 | 0.0 | 2 |

### Revenue Tier Classification (Low / Medium / High)
| Model | accuracy | macro_f1 | roc_auc |
| :--- | ---: | ---: | ---: |
| gaussian_nb | 0.6415 | 0.5361 | 0.7686 |
| min_distance | 0.566 | 0.4252 | 0.0 |
| poly_logreg | 0.7075 | 0.5456 | 0.7765 |
| svc_rbf | 0.6132 | 0.4588 | 0.7666 |
| mlp_clf | 0.6038 | 0.4467 | 0.685 |
| knn_clf | 0.5472 | 0.4319 | 0.7458 |
| decision_tree_clf | 0.783 | 0.5161 | 0.8232 |
| logreg | 0.7547 | 0.6076 | 0.8844 |
| random_forest_clf | 0.7736 | 0.5951 | 0.8642 |
| xgboost_clf | 0.8208 | 0.6625 | 0.9196 |

### Rating Tier Classification (Low / Medium / High)
| Model | accuracy | macro_f1 | roc_auc |
| :--- | ---: | ---: | ---: |
| gaussian_nb | 0.3396 | 0.2599 | 0.574 |
| min_distance | 0.3623 | 0.328 | 0.0 |
| poly_logreg | 0.3585 | 0.3598 | 0.5469 |
| svc_rbf | 0.3623 | 0.3645 | 0.5722 |
| mlp_clf | 0.3245 | 0.3244 | 0.5353 |
| knn_clf | 0.366 | 0.3651 | 0.5714 |
| decision_tree_clf | 0.4226 | 0.4162 | 0.5774 |
| logreg | 0.3774 | 0.3778 | 0.5837 |
| random_forest_clf | 0.4 | 0.395 | 0.5701 |
| xgboost_clf | 0.3925 | 0.3816 | 0.5736 |

### K-Means Market Segmentation (Best K=2, Silhouette=0.2184)
| Cluster | Movies | Mean log1p(Revenue) | Median Budget (USD) |
| :--- | ---: | ---: | ---: |
| C0 | 83 | 11.1608 | $40,515 |
| C1 | 341 | 14.0552 | $500,000 |

### Ablation: Revenue on Scraped Trailers (n=34)
| Model | rmse_log | mae_log | r2_log | mdape_pct |
| :--- | ---: | ---: | ---: | ---: |
| none | 2.2974 | 1.8311 | 0.2677 | 103.05 |
| raw | 4.3118 | 3.6384 | -1.5794 | 99.96 |
| filtered | 3.8606 | 3.2718 | -1.0678 | 99.69 |
