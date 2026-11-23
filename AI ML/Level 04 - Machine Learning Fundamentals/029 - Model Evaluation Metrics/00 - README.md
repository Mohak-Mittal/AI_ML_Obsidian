---
title: "029 - Model Evaluation Metrics"
type: ai-topic-readme
level: "Level 04 - Machine Learning Fundamentals"
tags:
  - ai-ml
  - ai-ml-mastery
---

# 029 - Model Evaluation Metrics

## Topic introduction

Measuring how good a model really is for every task type.

Part of [[Level 04 - Machine Learning Fundamentals/00 - README|Level 04 - Machine Learning Fundamentals]].

## What I will learn in this folder

By the end of this topic I should be able to explain and use every item below without copying. This topic contains 54 notes: 54 concept notes.

## Child concept notes (in learning order)
1. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/01 - Choosing Metrics|Choosing Metrics]]
2. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/02 - Accuracy|Accuracy]]
3. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/03 - Confusion Matrix|Confusion Matrix]]
4. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/04 - Precision|Precision]]
5. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/05 - Recall|Recall]]
6. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/06 - F1 Score|F1 Score]]
7. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/07 - F-Beta Score|F-Beta Score]]
8. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/08 - Specificity|Specificity]]
9. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/09 - Sensitivity|Sensitivity]]
10. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/10 - Balanced Accuracy|Balanced Accuracy]]
11. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/11 - Matthews Correlation Coefficient|Matthews Correlation Coefficient]]
12. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/12 - Cohen Kappa|Cohen Kappa]]
13. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/13 - ROC Curve|ROC Curve]]
14. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/14 - AUC-ROC|AUC-ROC]]
15. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/15 - Precision-Recall Curve|Precision-Recall Curve]]
16. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/16 - Average Precision|Average Precision]]
17. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/17 - Log Loss|Log Loss]]
18. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/18 - Brier Score|Brier Score]]
19. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/19 - Top-k Accuracy|Top-k Accuracy]]
20. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/20 - Macro Micro and Weighted Averaging|Macro Micro and Weighted Averaging]]
21. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/21 - Multi-Label Metrics|Multi-Label Metrics]]
22. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/22 - Hamming Loss|Hamming Loss]]
23. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/23 - Jaccard Index|Jaccard Index]]
24. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/24 - Mean Squared Error Metrics|Mean Squared Error Metrics]]
25. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/25 - RMSE|RMSE]]
26. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/26 - MAE|MAE]]
27. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/27 - MAPE and SMAPE|MAPE and SMAPE]]
28. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/28 - R-Squared|R-Squared]]
29. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/29 - Adjusted R-Squared|Adjusted R-Squared]]
30. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/30 - Explained Variance|Explained Variance]]
31. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/31 - Quantile Metrics|Quantile Metrics]]
32. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/32 - Ranking Metrics|Ranking Metrics]]
33. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/33 - MRR|MRR]]
34. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/34 - NDCG|NDCG]]
35. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/35 - MAP|MAP]]
36. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/36 - Hit Rate|Hit Rate]]
37. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/37 - Clustering Metrics|Clustering Metrics]]
38. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/38 - Silhouette Score|Silhouette Score]]
39. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/39 - Adjusted Rand Index|Adjusted Rand Index]]
40. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/40 - Normalized Mutual Information|Normalized Mutual Information]]
41. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/41 - Davies-Bouldin Index|Davies-Bouldin Index]]
42. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/42 - Calinski-Harabasz Index|Calinski-Harabasz Index]]
43. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/43 - Segmentation Metrics|Segmentation Metrics]]
44. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/44 - Detection Metrics mAP|Detection Metrics mAP]]
45. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/45 - BLEU|BLEU]]
46. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/46 - ROUGE|ROUGE]]
47. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/47 - METEOR|METEOR]]
48. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/48 - BERTScore|BERTScore]]
49. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/49 - Word Error Rate|Word Error Rate]]
50. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/50 - FID and Inception Score|FID and Inception Score]]
51. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/51 - Business Metrics and Cost-Based Evaluation|Business Metrics and Cost-Based Evaluation]]
52. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/52 - Lift and Gain Charts|Lift and Gain Charts]]
53. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/53 - Statistical Significance of Metrics|Statistical Significance of Metrics]]
54. [[Level 04 - Machine Learning Fundamentals/029 - Model Evaluation Metrics/54 - Confidence Intervals for Metrics|Confidence Intervals for Metrics]]

## Prerequisites

- [[Level 04 - Machine Learning Fundamentals/028 - Regularization and Overfitting Control/00 - README|028 - Regularization and Overfitting Control]]

## Related topics

- [[Level 04 - Machine Learning Fundamentals/028 - Regularization and Overfitting Control/00 - README|028 - Regularization and Overfitting Control]]
- [[Level 04 - Machine Learning Fundamentals/030 - Validation and Hyperparameter Tuning/00 - README|030 - Validation and Hyperparameter Tuning]]

## Topic completion checklist

- [ ] I have worked through all 54 notes in the order above.
- [ ] Every note's mastery checklist is ticked.
- [ ] I have written my own practical examples for each note.
- [ ] I can explain the main ideas of this topic without looking at notes.
- [ ] I have built at least one small project using this topic.
- [ ] I have written my personal summary below.

## My personal summary

<!-- Write your own summary of this topic here. -->

