---
title: "022 - Data Splitting Sampling and Imbalance"
type: ai-topic-readme
level: "Level 03 - Data Preparation and Feature Engineering"
tags:
  - ai-ml
  - ai-ml-mastery
---

# 022 - Data Splitting Sampling and Imbalance

## Topic introduction

Splitting data honestly, sampling it well and handling rare classes.

Part of [[Level 03 - Data Preparation and Feature Engineering/00 - README|Level 03 - Data Preparation and Feature Engineering]].

## What I will learn in this folder

By the end of this topic I should be able to explain and use every item below without copying. This topic contains 37 notes: 37 concept notes.

## Child concept notes (in learning order)
1. [[Level 03 - Data Preparation and Feature Engineering/022 - Data Splitting Sampling and Imbalance/01 - Train Validation and Test Sets|Train Validation and Test Sets]]
2. [[Level 03 - Data Preparation and Feature Engineering/022 - Data Splitting Sampling and Imbalance/02 - Holdout Splitting|Holdout Splitting]]
3. [[Level 03 - Data Preparation and Feature Engineering/022 - Data Splitting Sampling and Imbalance/03 - Stratified Splitting|Stratified Splitting]]
4. [[Level 03 - Data Preparation and Feature Engineering/022 - Data Splitting Sampling and Imbalance/04 - Group Splitting|Group Splitting]]
5. [[Level 03 - Data Preparation and Feature Engineering/022 - Data Splitting Sampling and Imbalance/05 - Time-Based Splitting|Time-Based Splitting]]
6. [[Level 03 - Data Preparation and Feature Engineering/022 - Data Splitting Sampling and Imbalance/06 - Random Seeds in Splits|Random Seeds in Splits]]
7. [[Level 03 - Data Preparation and Feature Engineering/022 - Data Splitting Sampling and Imbalance/07 - Data Leakage Overview|Data Leakage Overview]]
8. [[Level 03 - Data Preparation and Feature Engineering/022 - Data Splitting Sampling and Imbalance/08 - Target Leakage|Target Leakage]]
9. [[Level 03 - Data Preparation and Feature Engineering/022 - Data Splitting Sampling and Imbalance/09 - Train-Test Contamination|Train-Test Contamination]]
10. [[Level 03 - Data Preparation and Feature Engineering/022 - Data Splitting Sampling and Imbalance/10 - Preprocessing Leakage|Preprocessing Leakage]]
11. [[Level 03 - Data Preparation and Feature Engineering/022 - Data Splitting Sampling and Imbalance/11 - Temporal Leakage|Temporal Leakage]]
12. [[Level 03 - Data Preparation and Feature Engineering/022 - Data Splitting Sampling and Imbalance/12 - Duplicate Leakage|Duplicate Leakage]]
13. [[Level 03 - Data Preparation and Feature Engineering/022 - Data Splitting Sampling and Imbalance/13 - Leakage Detection|Leakage Detection]]
14. [[Level 03 - Data Preparation and Feature Engineering/022 - Data Splitting Sampling and Imbalance/14 - Random Sampling|Random Sampling]]
15. [[Level 03 - Data Preparation and Feature Engineering/022 - Data Splitting Sampling and Imbalance/15 - Stratified Sampling|Stratified Sampling]]
16. [[Level 03 - Data Preparation and Feature Engineering/022 - Data Splitting Sampling and Imbalance/16 - Cluster Sampling|Cluster Sampling]]
17. [[Level 03 - Data Preparation and Feature Engineering/022 - Data Splitting Sampling and Imbalance/17 - Systematic Sampling|Systematic Sampling]]
18. [[Level 03 - Data Preparation and Feature Engineering/022 - Data Splitting Sampling and Imbalance/18 - Reservoir Sampling|Reservoir Sampling]]
19. [[Level 03 - Data Preparation and Feature Engineering/022 - Data Splitting Sampling and Imbalance/19 - Importance Sampling for Data|Importance Sampling for Data]]
20. [[Level 03 - Data Preparation and Feature Engineering/022 - Data Splitting Sampling and Imbalance/20 - Class Imbalance Overview|Class Imbalance Overview]]
21. [[Level 03 - Data Preparation and Feature Engineering/022 - Data Splitting Sampling and Imbalance/21 - Random Oversampling|Random Oversampling]]
22. [[Level 03 - Data Preparation and Feature Engineering/022 - Data Splitting Sampling and Imbalance/22 - Random Undersampling|Random Undersampling]]
23. [[Level 03 - Data Preparation and Feature Engineering/022 - Data Splitting Sampling and Imbalance/23 - SMOTE|SMOTE]]
24. [[Level 03 - Data Preparation and Feature Engineering/022 - Data Splitting Sampling and Imbalance/24 - ADASYN|ADASYN]]
25. [[Level 03 - Data Preparation and Feature Engineering/022 - Data Splitting Sampling and Imbalance/25 - Borderline SMOTE|Borderline SMOTE]]
26. [[Level 03 - Data Preparation and Feature Engineering/022 - Data Splitting Sampling and Imbalance/26 - Tomek Links|Tomek Links]]
27. [[Level 03 - Data Preparation and Feature Engineering/022 - Data Splitting Sampling and Imbalance/27 - Edited Nearest Neighbors|Edited Nearest Neighbors]]
28. [[Level 03 - Data Preparation and Feature Engineering/022 - Data Splitting Sampling and Imbalance/28 - Class Weights|Class Weights]]
29. [[Level 03 - Data Preparation and Feature Engineering/022 - Data Splitting Sampling and Imbalance/29 - Cost-Sensitive Learning|Cost-Sensitive Learning]]
30. [[Level 03 - Data Preparation and Feature Engineering/022 - Data Splitting Sampling and Imbalance/30 - Focal Loss for Imbalance|Focal Loss for Imbalance]]
31. [[Level 03 - Data Preparation and Feature Engineering/022 - Data Splitting Sampling and Imbalance/31 - Threshold Moving|Threshold Moving]]
32. [[Level 03 - Data Preparation and Feature Engineering/022 - Data Splitting Sampling and Imbalance/32 - Anomaly Framing for Rare Events|Anomaly Framing for Rare Events]]
33. [[Level 03 - Data Preparation and Feature Engineering/022 - Data Splitting Sampling and Imbalance/33 - Evaluation Under Imbalance|Evaluation Under Imbalance]]
34. [[Level 03 - Data Preparation and Feature Engineering/022 - Data Splitting Sampling and Imbalance/34 - Dataset Shift Types|Dataset Shift Types]]
35. [[Level 03 - Data Preparation and Feature Engineering/022 - Data Splitting Sampling and Imbalance/35 - Covariate Shift|Covariate Shift]]
36. [[Level 03 - Data Preparation and Feature Engineering/022 - Data Splitting Sampling and Imbalance/36 - Label Shift|Label Shift]]
37. [[Level 03 - Data Preparation and Feature Engineering/022 - Data Splitting Sampling and Imbalance/37 - Concept Drift|Concept Drift]]

## Prerequisites

- [[Level 03 - Data Preparation and Feature Engineering/021 - Feature Selection/00 - README|021 - Feature Selection]]

## Related topics

- [[Level 03 - Data Preparation and Feature Engineering/021 - Feature Selection/00 - README|021 - Feature Selection]]
- [[Level 03 - Data Preparation and Feature Engineering/023 - Data Augmentation and Synthetic Data/00 - README|023 - Data Augmentation and Synthetic Data]]

## Topic completion checklist

- [ ] I have worked through all 37 notes in the order above.
- [ ] Every note's mastery checklist is ticked.
- [ ] I have written my own practical examples for each note.
- [ ] I can explain the main ideas of this topic without looking at notes.
- [ ] I have built at least one small project using this topic.
- [ ] I have written my personal summary below.

## My personal summary

<!-- Write your own summary of this topic here. -->

