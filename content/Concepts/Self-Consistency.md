---
type: concept
aliases: [self-consistency, CoT-SC, self-consistency decoding]
course: [AGAI]
tags: [llm, prompting, reasoning, test-time-compute]
status: complete
---

# Self-Consistency

## Definition

> [!definition] Self-consistency (Wang, Xuezhi et al., ICLR 2023)
> An inference-time technique for LLM reasoning: **sample multiple diverse reasoning paths** for the same question (for example with [[Chain-of-Thought Prompting|chain-of-thought prompting]]), **aggregate them by their final answer**, and **return the most common answer** (majority vote). It rests on the idea that if several different reasoning paths independently arrive at the same answer, that answer is more likely to be correct.

## Intuition

> [!intuition] Many routes, one destination
> A single sampled chain of thought can take a wrong turn early and confidently follow it to a wrong answer. Wrong turns tend to scatter: different mistakes lead to different wrong answers. Correct reasoning tends to converge: there are many ways to reach the right answer, and they all end in the same place. Voting over final answers lets the agreeing correct chains outnumber the scattered wrong ones.

> [!example] Bat and ball
> "A bat and a ball cost €1.10 together. The bat costs €1 more than the ball. How much does the ball cost?" Five sampled chains end in €0.05, €0.10, €0.05, €0.05, €0.10. The vote returns €0.05, the correct answer, three votes to two.

## Mathematical Formulation

$$\hat{a} = \arg\max_{a} \sum_{i=1}^{K} \mathbb{1}[a_i = a]$$

where:
- $K$ is the number of sampled reasoning paths
- $a_i$ is the final answer extracted from the $i$-th path (the reasoning itself is ignored in the vote)
- $\mathbb{1}[\cdot]$ is 1 when its condition holds and 0 otherwise
- $\hat{a}$ is the returned answer, the most frequent one

```pseudo
Algorithm: Self-consistency
───────────────────────────
Input: question x, LLM, number of samples K
answers ← empty list
repeat K times:
    chain ← LLM(x + CoT prompt), sampled with temperature > 0   // diverse paths
    append final_answer(chain) to answers
return the most frequent element of answers                   // majority vote
```

## Key Properties / Variants

- **Cost: $K$ LLM calls**, one per sampled path; the vote is ordinary code. Outside the course material: Wang et al. report accuracy rising with $K$ and levelling off, an instance of [[Test-Time Compute Scaling]].
- **No extra model.** It needs no verifier or reward model, and no training.
- **Needs comparable answers.** Votes are counted by equality of final answers, so it suits maths, multiple choice and short plans; free-form text answers are hard to vote over.
- **Needs diversity.** The paths must differ, so they are sampled with randomness; identical greedy chains would all make the same mistake.
- **Compared with best-of-N.** Best-of-N also samples $N$ answers but picks the one a verifier scores highest. It costs the verifier calls and is only as good as the verifier, but it can pick a correct minority answer that a vote would discard. A weighted best-of-N sums verifier scores over samples that share a final answer, combining the two.
- **Compared with [[Tree of Thoughts]].** Self-consistency runs its chains independently and judges only finished answers; tree of thoughts evaluates and prunes partial chains as it goes.
- **Training analogue.** [[GRPO]] also samples a group of solutions to the same question, but uses their relative rewards to update the model instead of to pick an answer.

## Connections

- Built on: [[Chain-of-Thought Prompting]], [[Large Language Models (LLM)]]
- Instance of: [[Test-Time Compute Scaling]]
- Compared with: [[Tree of Thoughts]], [[Self-Refine]]
- Related training method: [[GRPO]]

## Appears In

- [[AGAI-L07b - Reasoning in LLMs]]
