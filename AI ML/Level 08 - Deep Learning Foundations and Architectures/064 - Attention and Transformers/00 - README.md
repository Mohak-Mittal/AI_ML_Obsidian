---
title: "064 - Attention and Transformers"
type: ai-topic-readme
level: "Level 08 - Deep Learning Foundations and Architectures"
tags:
  - ai-ml
  - ai-ml-mastery
---

# 064 - Attention and Transformers

## Topic introduction

The attention mechanism and the transformer architecture.

Part of [[Level 08 - Deep Learning Foundations and Architectures/00 - README|Level 08 - Deep Learning Foundations and Architectures]].

## What I will learn in this folder

By the end of this topic I should be able to explain and use every item below without copying. This topic contains 40 notes: 40 concept notes.

## Child concept notes (in learning order)
1. [[Level 08 - Deep Learning Foundations and Architectures/064 - Attention and Transformers/01 - Attention Motivation|Attention Motivation]]
2. [[Level 08 - Deep Learning Foundations and Architectures/064 - Attention and Transformers/02 - Additive Attention|Additive Attention]]
3. [[Level 08 - Deep Learning Foundations and Architectures/064 - Attention and Transformers/03 - Multiplicative Attention|Multiplicative Attention]]
4. [[Level 08 - Deep Learning Foundations and Architectures/064 - Attention and Transformers/04 - Soft vs Hard Attention|Soft vs Hard Attention]]
5. [[Level 08 - Deep Learning Foundations and Architectures/064 - Attention and Transformers/05 - Self-Attention|Self-Attention]]
6. [[Level 08 - Deep Learning Foundations and Architectures/064 - Attention and Transformers/06 - Scaled Dot-Product Attention|Scaled Dot-Product Attention]]
7. [[Level 08 - Deep Learning Foundations and Architectures/064 - Attention and Transformers/07 - Query Key and Value|Query Key and Value]]
8. [[Level 08 - Deep Learning Foundations and Architectures/064 - Attention and Transformers/08 - Multi-Head Attention|Multi-Head Attention]]
9. [[Level 08 - Deep Learning Foundations and Architectures/064 - Attention and Transformers/09 - Masked Attention|Masked Attention]]
10. [[Level 08 - Deep Learning Foundations and Architectures/064 - Attention and Transformers/10 - Cross-Attention|Cross-Attention]]
11. [[Level 08 - Deep Learning Foundations and Architectures/064 - Attention and Transformers/11 - Positional Encoding|Positional Encoding]]
12. [[Level 08 - Deep Learning Foundations and Architectures/064 - Attention and Transformers/12 - Sinusoidal Encoding|Sinusoidal Encoding]]
13. [[Level 08 - Deep Learning Foundations and Architectures/064 - Attention and Transformers/13 - Learned Positional Embeddings|Learned Positional Embeddings]]
14. [[Level 08 - Deep Learning Foundations and Architectures/064 - Attention and Transformers/14 - Relative Position Encodings|Relative Position Encodings]]
15. [[Level 08 - Deep Learning Foundations and Architectures/064 - Attention and Transformers/15 - Rotary Position Embedding|Rotary Position Embedding]]
16. [[Level 08 - Deep Learning Foundations and Architectures/064 - Attention and Transformers/16 - ALiBi|ALiBi]]
17. [[Level 08 - Deep Learning Foundations and Architectures/064 - Attention and Transformers/17 - Transformer Encoder|Transformer Encoder]]
18. [[Level 08 - Deep Learning Foundations and Architectures/064 - Attention and Transformers/18 - Transformer Decoder|Transformer Decoder]]
19. [[Level 08 - Deep Learning Foundations and Architectures/064 - Attention and Transformers/19 - Encoder-Decoder Transformer|Encoder-Decoder Transformer]]
20. [[Level 08 - Deep Learning Foundations and Architectures/064 - Attention and Transformers/20 - Feed-Forward Blocks|Feed-Forward Blocks]]
21. [[Level 08 - Deep Learning Foundations and Architectures/064 - Attention and Transformers/21 - Residual Connections and Layer Norm|Residual Connections and Layer Norm]]
22. [[Level 08 - Deep Learning Foundations and Architectures/064 - Attention and Transformers/22 - Attention Complexity|Attention Complexity]]
23. [[Level 08 - Deep Learning Foundations and Architectures/064 - Attention and Transformers/23 - Efficient Attention|Efficient Attention]]
24. [[Level 08 - Deep Learning Foundations and Architectures/064 - Attention and Transformers/24 - Sparse Attention|Sparse Attention]]
25. [[Level 08 - Deep Learning Foundations and Architectures/064 - Attention and Transformers/25 - Linear Attention|Linear Attention]]
26. [[Level 08 - Deep Learning Foundations and Architectures/064 - Attention and Transformers/26 - Longformer and BigBird|Longformer and BigBird]]
27. [[Level 08 - Deep Learning Foundations and Architectures/064 - Attention and Transformers/27 - Flash Attention|Flash Attention]]
28. [[Level 08 - Deep Learning Foundations and Architectures/064 - Attention and Transformers/28 - Multi-Query and Grouped-Query Attention|Multi-Query and Grouped-Query Attention]]
29. [[Level 08 - Deep Learning Foundations and Architectures/064 - Attention and Transformers/29 - Sliding Window Attention|Sliding Window Attention]]
30. [[Level 08 - Deep Learning Foundations and Architectures/064 - Attention and Transformers/30 - Ring Attention|Ring Attention]]
31. [[Level 08 - Deep Learning Foundations and Architectures/064 - Attention and Transformers/31 - Vision Transformer|Vision Transformer]]
32. [[Level 08 - Deep Learning Foundations and Architectures/064 - Attention and Transformers/32 - Swin Transformer|Swin Transformer]]
33. [[Level 08 - Deep Learning Foundations and Architectures/064 - Attention and Transformers/33 - DeiT|DeiT]]
34. [[Level 08 - Deep Learning Foundations and Architectures/064 - Attention and Transformers/34 - Audio Transformers|Audio Transformers]]
35. [[Level 08 - Deep Learning Foundations and Architectures/064 - Attention and Transformers/35 - Perceiver|Perceiver]]
36. [[Level 08 - Deep Learning Foundations and Architectures/064 - Attention and Transformers/36 - Transformer Variants|Transformer Variants]]
37. [[Level 08 - Deep Learning Foundations and Architectures/064 - Attention and Transformers/37 - Attention Visualization|Attention Visualization]]
38. [[Level 08 - Deep Learning Foundations and Architectures/064 - Attention and Transformers/38 - Mechanistic View of Attention|Mechanistic View of Attention]]
39. [[Level 08 - Deep Learning Foundations and Architectures/064 - Attention and Transformers/39 - Transformer Scaling|Transformer Scaling]]
40. [[Level 08 - Deep Learning Foundations and Architectures/064 - Attention and Transformers/40 - Transformer Training Tips|Transformer Training Tips]]

## Prerequisites

- [[Level 08 - Deep Learning Foundations and Architectures/063 - Recurrent Neural Networks/00 - README|063 - Recurrent Neural Networks]]

## Related topics

- [[Level 08 - Deep Learning Foundations and Architectures/063 - Recurrent Neural Networks/00 - README|063 - Recurrent Neural Networks]]
- [[Level 08 - Deep Learning Foundations and Architectures/065 - Autoencoders and Representation Learning/00 - README|065 - Autoencoders and Representation Learning]]

## Topic completion checklist

- [ ] I have worked through all 40 notes in the order above.
- [ ] Every note's mastery checklist is ticked.
- [ ] I have written my own practical examples for each note.
- [ ] I can explain the main ideas of this topic without looking at notes.
- [ ] I have built at least one small project using this topic.
- [ ] I have written my personal summary below.

## My personal summary

<!-- Write your own summary of this topic here. -->

