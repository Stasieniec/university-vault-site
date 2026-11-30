---
type: concept
aliases: [data drift, distribution shift, data distribution shift, feature drift, concept drift, covariate shift, PSI, population stability index]
course: [EPRM]
tags: [mlops, monitoring, production]
status: complete
---

# Data Drift

## Definition

> [!definition] Data drift
> **Data drift** is a change, after deployment, in the distribution of the production data (inputs, labels, or the relation between them) compared with the training data. In the EPRM course it is watched at three points: the **input data** (raw characteristics and distributions), the **features** (distribution shift) and the **output** (probability shift, output distribution shift). Drift makes an ML system **fail silently**: nothing crashes, the predictions just get worse.

## Intuition

> [!intuition] The world moves, the model does not
> A model is a snapshot of the world at training time. When the world changes, the data changes ("world change = data change"), and the model keeps applying old patterns to new data. A fraud model trained before a new payment method existed has never seen what fraud with it looks like. Unlike a bug, this throws no error and returns status 200, so it shows up only if someone measures the data or the outcomes.

## Kinds of shift

General ML terminology, outside the EPRM slides, splits drift by which part of the joint distribution $P(X, Y)$ of inputs $X$ and labels $Y$ changes:

- **Covariate shift**: $P(X)$ changes, $P(Y \mid X)$ stays. The inputs look different, but the right answer for a given input is the same. Example: more transactions from a new country.
- **Label shift** (prior shift): $P(Y)$ changes, $P(X \mid Y)$ stays. Example: the share of fraudulent transactions doubles.
- **Concept drift**: $P(Y \mid X)$ changes: the same input now deserves a different answer. Example: fraudsters change tactics, so a transaction pattern that used to be safe is now suspicious.

Input and feature monitoring can see covariate shift without labels. Concept drift cannot be seen in the inputs, or in the outputs of a fixed model, since neither distribution changes: it needs labels (predictive performance) or shows up in business metrics. Kästner also mentions **schema drift**: a silent change in the format of the input data (a renamed column, a unit change), which looks like sudden drift and is really a pipeline problem.

## Measuring it: the population stability index

The EPRM lecture's example of a drift gauge is the **PSI** (population stability index). Split a feature's range into bins, and compare the share of training data in each bin with the share of recent production data:

$$\text{PSI} = \sum_{i=1}^{B} (a_i - e_i)\,\ln\frac{a_i}{e_i}$$

where:
- $B$ is the number of bins;
- $e_i$ is the expected share: the fraction of the reference (training) data in bin $i$;
- $a_i$ is the actual share: the fraction of recent production data in bin $i$.

Each term is never negative, because $a_i - e_i$ and $\ln(a_i/e_i)$ always have the same sign, so PSI is 0 when the two distributions match and grows as they move apart. It is the symmetric form of the KL divergence between the two binned distributions. A widely used convention from credit scoring (outside the course) reads below 0.1 as stable and above 0.25 as a large shift. Empty bins need a small floor value, since $\ln 0$ is undefined.

Other common tests (outside the course): the Kolmogorov-Smirnov test for numeric features, the chi-squared test for categorical ones. Tools such as Evidently and Alibi Detect compute these (named in Kästner's Chapter 13).

## Key Properties

- **Silent:** drift causes no crash, which is why it needs telemetry and alerts.
- **Label-free detection:** input, feature and output distributions can be compared without knowing the right answers, so they warn earlier than predictive performance, whose labels may arrive weeks later.
- **A shift is a signal:** a shifted distribution says "look here"; it does not always mean the model got worse, and some shifts come from broken upstream data.
- **Different from training-serving skew:** [[Training-Serving Skew]] is a mismatch in how training and serving compute features, a bug present from day one. Drift is a change in the world after deployment.
- **Fixes:** retraining on recent data (the training DAG from EPRM week 4), or fixing the upstream pipeline when the drift is a data bug.

## Connections

- Monitored as part of: [[ML Monitoring]] (data monitoring)
- Compared with: [[Training-Serving Skew]]
- Handled in the lifecycle of: [[MLOps]] (monitor, then retrain)

## Appears In

- [[EPRM-L05 - Telemetry and CI-CD]]
- [[EPRM-Book Ch13 - Planning for Operations]]
- [[EPRM-Book Ch19 - Testing and Experimenting in Production]]
