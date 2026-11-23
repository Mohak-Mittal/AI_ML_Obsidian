---
title: "039 - Gradient Boosting and Boosting Methods"
type: ai-topic-readme
level: "Level 05 - Classical Machine Learning Algorithms"
tags:
  - ai-ml
  - ai-ml-mastery
---

# 039 - Gradient Boosting and Boosting Methods

## Topic introduction

Sequentially fitting weak learners to build strong ones.

Part of [[Level 05 - Classical Machine Learning Algorithms/00 - README|Level 05 - Classical Machine Learning Algorithms]].

## What I will learn in this folder

By the end of this topic I should be able to explain and use every item below without copying. This topic contains 36 notes: 36 concept notes.

## Child concept notes (in learning order)
1. [[Level 05 - Classical Machine Learning Algorithms/039 - Gradient Boosting and Boosting Methods/01 - Boosting Idea|Boosting Idea]]
2. [[Level 05 - Classical Machine Learning Algorithms/039 - Gradient Boosting and Boosting Methods/02 - Weak and Strong Learners|Weak and Strong Learners]]
3. [[Level 05 - Classical Machine Learning Algorithms/039 - Gradient Boosting and Boosting Methods/03 - AdaBoost|AdaBoost]]
4. [[Level 05 - Classical Machine Learning Algorithms/039 - Gradient Boosting and Boosting Methods/04 - AdaBoost Loss View|AdaBoost Loss View]]
5. [[Level 05 - Classical Machine Learning Algorithms/039 - Gradient Boosting and Boosting Methods/05 - LogitBoost|LogitBoost]]
6. [[Level 05 - Classical Machine Learning Algorithms/039 - Gradient Boosting and Boosting Methods/06 - Gradient Boosting Machines|Gradient Boosting Machines]]
7. [[Level 05 - Classical Machine Learning Algorithms/039 - Gradient Boosting and Boosting Methods/07 - Gradient Boosting as Functional Gradient Descent|Gradient Boosting as Functional Gradient Descent]]
8. [[Level 05 - Classical Machine Learning Algorithms/039 - Gradient Boosting and Boosting Methods/08 - Shrinkage and Learning Rate|Shrinkage and Learning Rate]]
9. [[Level 05 - Classical Machine Learning Algorithms/039 - Gradient Boosting and Boosting Methods/09 - Subsampling in Boosting|Subsampling in Boosting]]
10. [[Level 05 - Classical Machine Learning Algorithms/039 - Gradient Boosting and Boosting Methods/10 - Boosting Tree Depth|Boosting Tree Depth]]
11. [[Level 05 - Classical Machine Learning Algorithms/039 - Gradient Boosting and Boosting Methods/11 - Gradient Boosting for Regression|Gradient Boosting for Regression]]
12. [[Level 05 - Classical Machine Learning Algorithms/039 - Gradient Boosting and Boosting Methods/12 - Gradient Boosting for Classification|Gradient Boosting for Classification]]
13. [[Level 05 - Classical Machine Learning Algorithms/039 - Gradient Boosting and Boosting Methods/13 - XGBoost|XGBoost]]
14. [[Level 05 - Classical Machine Learning Algorithms/039 - Gradient Boosting and Boosting Methods/14 - XGBoost Regularized Objective|XGBoost Regularized Objective]]
15. [[Level 05 - Classical Machine Learning Algorithms/039 - Gradient Boosting and Boosting Methods/15 - XGBoost Split Finding|XGBoost Split Finding]]
16. [[Level 05 - Classical Machine Learning Algorithms/039 - Gradient Boosting and Boosting Methods/16 - LightGBM|LightGBM]]
17. [[Level 05 - Classical Machine Learning Algorithms/039 - Gradient Boosting and Boosting Methods/17 - Leaf-Wise Growth|Leaf-Wise Growth]]
18. [[Level 05 - Classical Machine Learning Algorithms/039 - Gradient Boosting and Boosting Methods/18 - Gradient-Based One-Side Sampling|Gradient-Based One-Side Sampling]]
19. [[Level 05 - Classical Machine Learning Algorithms/039 - Gradient Boosting and Boosting Methods/19 - Exclusive Feature Bundling|Exclusive Feature Bundling]]
20. [[Level 05 - Classical Machine Learning Algorithms/039 - Gradient Boosting and Boosting Methods/20 - CatBoost|CatBoost]]
21. [[Level 05 - Classical Machine Learning Algorithms/039 - Gradient Boosting and Boosting Methods/21 - Ordered Boosting|Ordered Boosting]]
22. [[Level 05 - Classical Machine Learning Algorithms/039 - Gradient Boosting and Boosting Methods/22 - Native Categorical Handling in Boosting|Native Categorical Handling in Boosting]]
23. [[Level 05 - Classical Machine Learning Algorithms/039 - Gradient Boosting and Boosting Methods/23 - HistGradientBoosting|HistGradientBoosting]]
24. [[Level 05 - Classical Machine Learning Algorithms/039 - Gradient Boosting and Boosting Methods/24 - NGBoost|NGBoost]]
25. [[Level 05 - Classical Machine Learning Algorithms/039 - Gradient Boosting and Boosting Methods/25 - Boosting with Custom Objectives|Boosting with Custom Objectives]]
26. [[Level 05 - Classical Machine Learning Algorithms/039 - Gradient Boosting and Boosting Methods/26 - Early Stopping in Boosting|Early Stopping in Boosting]]
27. [[Level 05 - Classical Machine Learning Algorithms/039 - Gradient Boosting and Boosting Methods/27 - Boosting Hyperparameter Tuning|Boosting Hyperparameter Tuning]]
28. [[Level 05 - Classical Machine Learning Algorithms/039 - Gradient Boosting and Boosting Methods/28 - Monotonic Constraints in Boosting|Monotonic Constraints in Boosting]]
29. [[Level 05 - Classical Machine Learning Algorithms/039 - Gradient Boosting and Boosting Methods/29 - DART Boosting|DART Boosting]]
30. [[Level 05 - Classical Machine Learning Algorithms/039 - Gradient Boosting and Boosting Methods/30 - Boosting for Ranking|Boosting for Ranking]]
31. [[Level 05 - Classical Machine Learning Algorithms/039 - Gradient Boosting and Boosting Methods/31 - LambdaMART|LambdaMART]]
32. [[Level 05 - Classical Machine Learning Algorithms/039 - Gradient Boosting and Boosting Methods/32 - SHAP for Tree Models|SHAP for Tree Models]]
33. [[Level 05 - Classical Machine Learning Algorithms/039 - Gradient Boosting and Boosting Methods/33 - Boosting vs Random Forests|Boosting vs Random Forests]]
34. [[Level 05 - Classical Machine Learning Algorithms/039 - Gradient Boosting and Boosting Methods/34 - Boosting for Tabular Data Dominance|Boosting for Tabular Data Dominance]]
35. [[Level 05 - Classical Machine Learning Algorithms/039 - Gradient Boosting and Boosting Methods/35 - Gradient Boosting on GPUs|Gradient Boosting on GPUs]]
36. [[Level 05 - Classical Machine Learning Algorithms/039 - Gradient Boosting and Boosting Methods/36 - Boosting Pitfalls|Boosting Pitfalls]]

## Prerequisites

- [[Level 05 - Classical Machine Learning Algorithms/038 - Ensemble Learning/00 - README|038 - Ensemble Learning]]

## Related topics

- [[Level 05 - Classical Machine Learning Algorithms/038 - Ensemble Learning/00 - README|038 - Ensemble Learning]]
- [[Level 05 - Classical Machine Learning Algorithms/040 - Special Supervised Settings/00 - README|040 - Special Supervised Settings]]

## Topic completion checklist

- [ ] I have worked through all 36 notes in the order above.
- [ ] Every note's mastery checklist is ticked.
- [ ] I have written my own practical examples for each note.
- [ ] I can explain the main ideas of this topic without looking at notes.
- [ ] I have built at least one small project using this topic.
- [ ] I have written my personal summary below.

## My personal summary

<!-- Write your own summary of this topic here. -->

