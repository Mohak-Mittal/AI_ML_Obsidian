---
title: "Study Guide"
type: ai-study-guide
tags:
  - ai-ml
  - ai-ml-mastery
---

# Study Guide

Back to [[AI ML/00 - Start Here]]

## How to use this vault

1. Open a topic README and read the learning order.
2. Work through the notes in order. Fill each section yourself — the notes are empty templates on purpose.
3. Write and run your own code in section 7 of every note.
4. Tick the mastery checklist only when it is honestly true.
5. Write a personal summary in the topic README when the topic is done.
6. Tick the topic off in the level README, then in [[AI ML/00 - Start Here]].

## Suggested order

The levels build on each other: mathematics, tooling, data preparation, ML fundamentals, classical algorithms, unsupervised learning, probabilistic methods, deep learning, then the application areas (language, vision, reinforcement learning, specialized areas), classical AI, engineering, responsibility and finally tools and research skills. After Level 04 you may branch into any application level that interests you.

## Status values

Each note has a `status` property in its frontmatter. Suggested values:

- `not-started`
- `learning`
- `practising`
- `mastered`
- `review`

## Note types

- `ai-concept` — every concept, algorithm, metric, architecture, tool or paper note
- `ai-topic-readme` — topic folder README
- `ai-level-readme` — level folder README

## Note sections

Every note has the same 12 sections: What is it, Why does it exist, When should I use it, How does it work, Syntax rules and mathematics, Parameters hyperparameters and outputs, My practical examples, Common mistakes, Edge cases, Related concepts, My personal notes and Mastery checklist.

## Suggested rhythm

- Learn: read a paper, book chapter or documentation and try examples (30–45 min).
- Practise: implement it from scratch or with a library (20–30 min).
- Review: revisit `learning` notes after 1 day, 1 week and 1 month.
- Build: finish each level with a small project that combines its topics.

## Optional Dataview queries

If you use the Dataview plugin, paste these into any note.

Notes not yet started in a folder:

````
```dataview
TABLE level, parent_topic
FROM "AI ML"
WHERE status = "not-started" AND type = "ai-concept"
SORT file.folder ASC
LIMIT 50
```
````

Mastered notes:

````
```dataview
LIST
FROM "AI ML"
WHERE status = "mastered"
```
````

Notes by status:

````
```dataview
TABLE length(rows) AS Count
FROM "AI ML"
WHERE type = "ai-concept"
GROUP BY status
```
````

## Primary references

- Standard textbooks in linear algebra, probability, statistics and machine learning
- Official documentation of scikit-learn, PyTorch, TensorFlow and Hugging Face
- Original research papers on arXiv and in major conferences
