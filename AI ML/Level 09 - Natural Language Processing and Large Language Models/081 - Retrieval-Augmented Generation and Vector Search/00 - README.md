---
title: "081 - Retrieval-Augmented Generation and Vector Search"
type: ai-topic-readme
level: "Level 09 - Natural Language Processing and Large Language Models"
tags:
  - ai-ml
  - ai-ml-mastery
---

# 081 - Retrieval-Augmented Generation and Vector Search

## Topic introduction

Grounding model outputs in external knowledge.

Part of [[Level 09 - Natural Language Processing and Large Language Models/00 - README|Level 09 - Natural Language Processing and Large Language Models]].

## What I will learn in this folder

By the end of this topic I should be able to explain and use every item below without copying. This topic contains 36 notes: 36 concept notes.

## Child concept notes (in learning order)
1. [[Level 09 - Natural Language Processing and Large Language Models/081 - Retrieval-Augmented Generation and Vector Search/01 - Why Retrieval Augmentation|Why Retrieval Augmentation]]
2. [[Level 09 - Natural Language Processing and Large Language Models/081 - Retrieval-Augmented Generation and Vector Search/02 - RAG Architecture|RAG Architecture]]
3. [[Level 09 - Natural Language Processing and Large Language Models/081 - Retrieval-Augmented Generation and Vector Search/03 - Document Loading and Parsing|Document Loading and Parsing]]
4. [[Level 09 - Natural Language Processing and Large Language Models/081 - Retrieval-Augmented Generation and Vector Search/04 - Chunking Strategies|Chunking Strategies]]
5. [[Level 09 - Natural Language Processing and Large Language Models/081 - Retrieval-Augmented Generation and Vector Search/05 - Metadata and Filtering|Metadata and Filtering]]
6. [[Level 09 - Natural Language Processing and Large Language Models/081 - Retrieval-Augmented Generation and Vector Search/06 - Embedding Models for Retrieval|Embedding Models for Retrieval]]
7. [[Level 09 - Natural Language Processing and Large Language Models/081 - Retrieval-Augmented Generation and Vector Search/07 - Dense Retrieval|Dense Retrieval]]
8. [[Level 09 - Natural Language Processing and Large Language Models/081 - Retrieval-Augmented Generation and Vector Search/08 - Sparse Retrieval|Sparse Retrieval]]
9. [[Level 09 - Natural Language Processing and Large Language Models/081 - Retrieval-Augmented Generation and Vector Search/09 - Hybrid Search|Hybrid Search]]
10. [[Level 09 - Natural Language Processing and Large Language Models/081 - Retrieval-Augmented Generation and Vector Search/10 - Reranking|Reranking]]
11. [[Level 09 - Natural Language Processing and Large Language Models/081 - Retrieval-Augmented Generation and Vector Search/11 - Cross-Encoders|Cross-Encoders]]
12. [[Level 09 - Natural Language Processing and Large Language Models/081 - Retrieval-Augmented Generation and Vector Search/12 - ColBERT and Late Interaction|ColBERT and Late Interaction]]
13. [[Level 09 - Natural Language Processing and Large Language Models/081 - Retrieval-Augmented Generation and Vector Search/13 - Vector Databases|Vector Databases]]
14. [[Level 09 - Natural Language Processing and Large Language Models/081 - Retrieval-Augmented Generation and Vector Search/14 - Approximate Nearest Neighbor Indexes|Approximate Nearest Neighbor Indexes]]
15. [[Level 09 - Natural Language Processing and Large Language Models/081 - Retrieval-Augmented Generation and Vector Search/15 - HNSW Index|HNSW Index]]
16. [[Level 09 - Natural Language Processing and Large Language Models/081 - Retrieval-Augmented Generation and Vector Search/16 - IVF and Product Quantization Indexes|IVF and Product Quantization Indexes]]
17. [[Level 09 - Natural Language Processing and Large Language Models/081 - Retrieval-Augmented Generation and Vector Search/17 - Query Rewriting|Query Rewriting]]
18. [[Level 09 - Natural Language Processing and Large Language Models/081 - Retrieval-Augmented Generation and Vector Search/18 - Query Expansion|Query Expansion]]
19. [[Level 09 - Natural Language Processing and Large Language Models/081 - Retrieval-Augmented Generation and Vector Search/19 - HyDE|HyDE]]
20. [[Level 09 - Natural Language Processing and Large Language Models/081 - Retrieval-Augmented Generation and Vector Search/20 - Multi-Query Retrieval|Multi-Query Retrieval]]
21. [[Level 09 - Natural Language Processing and Large Language Models/081 - Retrieval-Augmented Generation and Vector Search/21 - Parent-Child Retrieval|Parent-Child Retrieval]]
22. [[Level 09 - Natural Language Processing and Large Language Models/081 - Retrieval-Augmented Generation and Vector Search/22 - Graph RAG|Graph RAG]]
23. [[Level 09 - Natural Language Processing and Large Language Models/081 - Retrieval-Augmented Generation and Vector Search/23 - Knowledge Graph Retrieval|Knowledge Graph Retrieval]]
24. [[Level 09 - Natural Language Processing and Large Language Models/081 - Retrieval-Augmented Generation and Vector Search/24 - Agentic RAG|Agentic RAG]]
25. [[Level 09 - Natural Language Processing and Large Language Models/081 - Retrieval-Augmented Generation and Vector Search/25 - Long-Context vs RAG|Long-Context vs RAG]]
26. [[Level 09 - Natural Language Processing and Large Language Models/081 - Retrieval-Augmented Generation and Vector Search/26 - Context Assembly|Context Assembly]]
27. [[Level 09 - Natural Language Processing and Large Language Models/081 - Retrieval-Augmented Generation and Vector Search/27 - Citation and Attribution|Citation and Attribution]]
28. [[Level 09 - Natural Language Processing and Large Language Models/081 - Retrieval-Augmented Generation and Vector Search/28 - Handling Conflicting Sources|Handling Conflicting Sources]]
29. [[Level 09 - Natural Language Processing and Large Language Models/081 - Retrieval-Augmented Generation and Vector Search/29 - RAG Evaluation|RAG Evaluation]]
30. [[Level 09 - Natural Language Processing and Large Language Models/081 - Retrieval-Augmented Generation and Vector Search/30 - Retrieval Metrics|Retrieval Metrics]]
31. [[Level 09 - Natural Language Processing and Large Language Models/081 - Retrieval-Augmented Generation and Vector Search/31 - Faithfulness Metrics|Faithfulness Metrics]]
32. [[Level 09 - Natural Language Processing and Large Language Models/081 - Retrieval-Augmented Generation and Vector Search/32 - RAG Failure Modes|RAG Failure Modes]]
33. [[Level 09 - Natural Language Processing and Large Language Models/081 - Retrieval-Augmented Generation and Vector Search/33 - RAG for Code|RAG for Code]]
34. [[Level 09 - Natural Language Processing and Large Language Models/081 - Retrieval-Augmented Generation and Vector Search/34 - Multimodal RAG|Multimodal RAG]]
35. [[Level 09 - Natural Language Processing and Large Language Models/081 - Retrieval-Augmented Generation and Vector Search/35 - Caching and Latency in RAG|Caching and Latency in RAG]]
36. [[Level 09 - Natural Language Processing and Large Language Models/081 - Retrieval-Augmented Generation and Vector Search/36 - Security of RAG Systems|Security of RAG Systems]]

## Prerequisites

- [[Level 09 - Natural Language Processing and Large Language Models/080 - Prompt Engineering and In-Context Learning/00 - README|080 - Prompt Engineering and In-Context Learning]]

## Related topics

- [[Level 09 - Natural Language Processing and Large Language Models/080 - Prompt Engineering and In-Context Learning/00 - README|080 - Prompt Engineering and In-Context Learning]]
- [[Level 09 - Natural Language Processing and Large Language Models/082 - LLM Agents and Tool Use/00 - README|082 - LLM Agents and Tool Use]]

## Topic completion checklist

- [ ] I have worked through all 36 notes in the order above.
- [ ] Every note's mastery checklist is ticked.
- [ ] I have written my own practical examples for each note.
- [ ] I can explain the main ideas of this topic without looking at notes.
- [ ] I have built at least one small project using this topic.
- [ ] I have written my personal summary below.

## My personal summary

<!-- Write your own summary of this topic here. -->

