---
type: concept
aliases: [Search-R1, SEARCH-R1]
course: [IR, AGAI]
tags: [rag, agentic-search, reinforcement-learning, llm]
status: complete
---

# SEARCH-R1

> [!definition] SEARCH-R1
> A retrieval-augmented reasoning system that uses [[Reinforcement Learning]] to train LLMs to **interleave reasoning and search**. The model learns when to search and what to search for through outcome-based rewards, without requiring demonstration data.

## Core Innovation

Extends [[DeepSeek-R1]]'s pure RL approach to retrieval-augmented generation:
- Model generates reasoning traces with **search queries** embedded
- Search engine retrieves documents at each query
- Retrieved content is inserted into the generation
- Only final answer correctness provides reward
- Trains on question-answer pairs only: no demonstrated search trajectories
- The retriever (E5 over a Wikipedia dump in the paper) stays fixed; only the language model's policy is trained

## Trajectory Format

```
<think>
[Reasoning about the problem]
</think>
<search>query to search engine</search>
<information>
[Retrieved documents inserted by system]
</information>
<think>
[Further reasoning with retrieved info]
</think>
<answer>
[Final answer]
</answer>
```

## Training Objective

> [!formula] **KL-regularised objective**
> $$\max_{\pi_\theta} \; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x; \mathcal{R})}\big[r_\phi(x, y)\big] - \beta\, \mathbb{D}_{\text{KL}}\big[\pi_\theta(y \mid x; \mathcal{R}) \,\|\, \pi_{\text{ref}}(y \mid x; \mathcal{R})\big]$$
>
> $r_\phi$ is exact match of the final answer; $\pi_{\text{ref}}$ is a frozen copy of the model from before RL; $\mathcal{R}$ is the search engine whose results are interleaved into the rollout.

> [!formula] **Masked RL Loss**
> $$\mathcal{L}(\theta) = -\sum_{t \in \mathcal{T}_{\text{model}}} \hat{A}_t \log \pi_\theta(y_t | y_{<t}, x)$$
>
> where $\mathcal{T}_{\text{model}}$ **excludes** tokens inside `<information>` tags (retrieved content).

**Why masking matters**:
- Retrieved content is not model-generated
- Prevents memorization of corpus
- Gradients reach only the model's own decisions

## Key Design Choices

| Choice | Recommendation | Rationale |
|--------|----------------|-----------|
| **Algorithm** | [[PPO]] over [[GRPO]] | GRPO converges faster but its reward collapses in long runs; PPO is stable with comparable final reward (Kanoulas' hypothesis: PPO's value model sees the retrieved evidence) |
| **Starting model** | Base | Base came out ahead on the 7B test results and often writes better queries; instruct starts faster, but RL closes the gap in training reward |
| **Documents per search** | 3 | Balance coverage vs noise |
| **Reward** | Rule-based outcome reward: exact match of the final answer, 1 or 0 | No process reward per query or passage, no human ratings, no neural reward model (avoided, following DeepSeek-R1), no format reward (the model kept to the tags anyway); a follow-up study (Jin et al., 2025) finds an added format reward helps and intermediate retrieval rewards hurt |
| **Loss masking** | Mask retrieved content | Training stability; the largest single gain in the ablations (about 9 points of average exact match, 7B base, PPO) |

## Comparison with Static RAG

| Aspect | Static [[Retrieval-Augmented Generation|RAG]] | SEARCH-R1 |
|--------|------------|-----------|
| **Retrieval timing** | Before generation | During reasoning |
| **Query source** | User query | Model-generated |
| **Number of retrievals** | Fixed | Adaptive |
| **Training** | None in retrieve-and-prepend RAG (model unchanged) | RL |
| **Multi-hop** | Limited | Natural |

## Results

SEARCH-R1 significantly outperforms static RAG on multi-hop reasoning benchmarks (HotpotQA, 2WikiMultiHop, MuSiQue), showing the value of iterative search.

## Connections

- Builds on [[DeepSeek-R1]] (pure RL for reasoning)
- Improves upon [[Retrieval-Augmented Generation]]
- Optimised with [[PPO]] or [[GRPO]] (PPO preferred for stability)
- Trains the [[ReAct]] loop; reuses [[Self-RAG]]'s masking of retrieved passages

## Appears In

- [[IR-L13 - RL for Reasoning and Search]]
- [[AGAI-L09 - Agentic Retrieval]]
- Jin et al., "Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning" (2025)
