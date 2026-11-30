---
type: concept
aliases: [test-time compute, inference-time compute, test-time scaling, inference-time scaling]
course: [AGAI]
tags: [llm, reasoning, scaling, test-time-compute]
status: complete
---

# Test-Time Compute Scaling

## Definition

> [!definition] Test-time compute scaling
> Improving an LLM's answers by **spending more computation at inference time** (when the question is asked) as well as on a larger or longer-trained model. Like the training [[Scaling Laws|scaling laws]], quality grows predictably with the inference budget. Snell et al. (2024) show that providing additional computation at test time enables better responses, and that allocating it well can be more effective than scaling model parameters.

## Intuition

> [!intuition] Think longer instead of growing bigger
> Training scaling laws give predictable gains but with diminishing returns: each further improvement needs a multiple of the previous model size, data and compute. Test-time compute is a second budget. A person who gets a hard question can answer immediately or take ten minutes and check their work; the ten minutes cost more but give a better answer. For an LLM, the extra minutes are extra tokens: longer reasoning, more samples, revisions or a search.

Two budgets:

- **Train-time compute:** a better model, through more or better training (pretraining, [[Supervised Fine-Tuning (SFT)|SFT]], RL).
- **Test-time compute:** a better answer from the same model, through more computation per question.

## Mathematical Formulation

There is no single formula. Read off Snell et al.'s plot: accuracy rises steadily as the generation budget doubles. The selection rules that turn $N$ samples $y_1, \dots, y_N$ for question $x$ into one answer:

$$\text{majority vote: } \hat{a} = \arg\max_a \sum_{i=1}^{N} \mathbb{1}[a_i = a] \qquad\qquad \text{best-of-}N\text{: } \hat{y} = y_{i^*},\; i^* = \arg\max_i r(x, y_i)$$

where:
- $a_i$ is the final answer of sample $y_i$
- $r(x, y_i)$ is a verifier (reward model) score for sample $y_i$

## Key Properties / Variants

Ways to spend test-time compute:

- **Longer single chains:** [[Chain-of-Thought Prompting|chain-of-thought]] and plan-and-solve make the model write more steps before answering.
- **Sequential revision:** [[Self-Refine]] critiques and rewrites one answer.
- **Parallel sampling:** [[Self-Consistency]] (majority vote) and best-of-N (verifier picks the best).
- **Search:** [[Tree of Thoughts]] generates, evaluates and prunes intermediate steps.
- **Trained-in thinking:** reasoning models such as OpenAI's o1 and [[DeepSeek-R1]] are trained with RL to produce a long chain of thought by themselves; OpenAI reports o1 improves with both more RL (train-time compute) and more thinking time (test-time compute).

Findings from Snell et al. (2024) on the MATH benchmark:

- accuracy rises with the generation budget for every method;
- from two samples up, best-of-N with votes weighted by a verifier's scores beats plain majority voting;
- outside the course material: a **compute-optimal** strategy beats spending the whole budget on parallel samples. Compute-optimal means choosing per question how to split the budget between sequential revisions and parallel samples, based on estimated difficulty; on easy and medium questions a small model with extra test-time compute can beat a model about 14 times larger, while on the hardest questions more pretraining wins.

Costs and limits:

- Every technique costs tokens, latency and LLM calls; reasoning models are sometimes too verbose, and balancing quality against tokens is open.
- Verifier-based selection is capped by the verifier's quality.
- Earlier sign of inference-time gains: [[In-Context Learning|in-context learning]] (Brown et al., 2020), where a large model learns a task from a few examples in its prompt.

## Connections

- Counterpart of: [[Scaling Laws]] (train-time scaling)
- Techniques: [[Chain-of-Thought Prompting]], [[Self-Refine]], [[Self-Consistency]], [[Tree of Thoughts]]
- Trained reasoning models: [[DeepSeek-R1]], [[GRPO]]
- Related: [[In-Context Learning]], [[Large Language Models (LLM)]]

## Appears In

- [[AGAI-L07b - Reasoning in LLMs]]
