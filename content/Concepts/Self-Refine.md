---
type: concept
aliases: [self-refine, self-refinement, iterative refinement with self-feedback]
course: [AGAI]
tags: [llm, prompting, reasoning, test-time-compute]
status: complete
---

# Self-Refine

## Definition

> [!definition] Self-refine (Madaan et al., NeurIPS 2023)
> An inference-time technique in which **the same LLM** improves its own answer in a loop: (1) generate an initial answer; (2) ask the LLM for **feedback** on it; (3) ask the LLM to **improve** the answer using that feedback; (4) repeat steps 2 and 3 until a **stopping condition** is reached. No supervised training data, additional training, reinforcement learning, extra model or external reward is used.

## Intuition

> [!intuition] Write, critique, rewrite
> The first answer an LLM produces is a first draft. People improve drafts by rereading them with a critical eye, and an LLM can do the same: as critic it reads a complete answer. The feedback then gives the rewrite a specific target ("step 2 adds instead of subtracting") instead of a vague "try again".

## Mathematical Formulation

```pseudo
Algorithm: Self-refine
──────────────────────
Input: task x, LLM, maximum rounds R
y ← LLM(generate prompt, x)                  // initial answer: 1 call
for r = 1 .. R:
    fb ← LLM(feedback prompt, x, y)          // critique: 1 call
    if fb says the answer needs no change:   // stopping condition
        break
    y ← LLM(refine prompt, x, y, fb)         // rewrite: 1 call
return y
```

Number of LLM calls with feedback and refinement as separate calls, running all $R$ rounds:

$$\text{calls} = 1 + 2R$$

where $1$ is the initial answer and each round costs one feedback and one refinement call. If the loop stops early on the feedback, fewer calls are made, so the cost is not known in advance.

## Key Properties / Variants

- **One model, three roles:** generator, feedback provider and refiner are the same LLM with different prompts.
- **Findings (Madaan et al.):** across diverse tasks, from dialogue responses to maths reasoning, Self-Refine's outputs were preferred over one-step generation by the same model, and even GPT-4 improved at test time.
- **Several LLM calls per question**, unlike chain-of-thought or plan-and-solve, which need one.
- **Sequential test-time compute.** Self-refine spends extra inference compute in sequence on one answer, where [[Self-Consistency]] spends it in parallel on many; both are forms of [[Test-Time Compute Scaling]].
- **Merged variant.** Feedback and refinement can be one call ("check your answer and correct it"), which makes one round 2 calls in total, as in Lab 3 of Agentic AI.
- **Weakness:** the critic has the same blind spots as the writer, so a model that cannot see its own mistake will approve it. Outside the course material: Huang et al. (ICLR 2024) found that without external feedback, LLMs often fail to correct their own reasoning errors and sometimes turn a correct answer into a wrong one.
- **Agents.** Feeding feedback back into the next attempt is the idea behind reflection in LLM agents, such as [[Reflexion]], where the feedback comes from the environment across attempts.

## Connections

- Built on: [[Large Language Models (LLM)]], [[Chain-of-Thought Prompting]]
- Instance of: [[Test-Time Compute Scaling]]
- Compared with: [[Self-Consistency]], [[Tree of Thoughts]]
- Related: [[Reflexion]]

## Appears In

- [[AGAI-L07b - Reasoning in LLMs]]
