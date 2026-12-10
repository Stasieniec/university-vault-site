---
type: concept
aliases: [Reflexion agent, verbal reinforcement learning]
course: [AGAI]
tags: [agents, llm, memory]
status: complete
---

# Reflexion

## Definition

> [!definition] Reflexion (Shinn et al., NeurIPS 2023)
> **Reflexion** is a framework that improves a language agent across repeated attempts at a task through **linguistic feedback**. After each attempt an evaluator scores the outcome, a self-reflection step turns that feedback into a natural-language lesson, and the lesson is stored in an **episodic memory** that the agent reads on its next attempt. The model's weights never change.

## Intuition

> [!intuition] Write down what went wrong, then read it before trying again
> A [[ReAct]] agent that fails a task keeps nothing from the failure: give it the same task again and it can make the same mistake. Reflexion is what a person does after a failed exam question: note in a sentence why the answer was wrong ("I only checked that the counts of brackets match, not their order") and look at that note before the next try. The note is specific, so it changes the next attempt where a bare "wrong" would not.

Three modules do the work:

- **Actor:** produces actions and trajectories, with ReAct or another reasoning strategy.
- **Evaluator:** scores the outcome, by exact match, heuristics or a human, or an LLM (the paper's own experiments use no human evaluator; they also use self-written unit tests).
- **Self-reflection:** converts the feedback into natural-language lessons and stores them in episodic memory.

The current **trajectory** is short-term memory; the stored reflections (the **experience**) are long-term memory. Feedback is internal (from the evaluator) or external (an observation or reward from the environment).

## Mathematical Formulation

The agent's policy is

$$\pi_\theta(a_i \mid s_i), \qquad \theta = \{M_a, \text{mem}\}$$

where:
- $a_i$, $s_i$: the action and the state at step $i$;
- $M_a$: the actor language model, with fixed weights;
- $\text{mem}$: the list of self-reflections $[sr_0, sr_1, \dots]$, extended after every trial.

```pseudo
Algorithm: Reinforcement via self-reflection
────────────────────────────────────────────
Initialize Actor M_a, Evaluator M_e, Self-Reflection M_sr
Generate trajectory τ_0 with π_θ; evaluate it with M_e
Generate reflection sr_0 with M_sr; mem ← [sr_0]; t ← 1
While M_e does not pass the trajectory and t < max trials:
  Generate τ_t = [a_0, o_0, ..., a_i, o_i] with π_θ
  Evaluate τ_t with M_e
  Generate reflection sr_t with M_sr; append it to mem
  t ← t + 1
```

(Shinn et al.'s Algorithm 1 writes "or", which would never stop on a failing task, so "and" is meant.)

## Key Properties / Variants

- **Verbal reinforcement learning:** the agent improves from a reward signal over trials, as in RL, but the update is text added to memory instead of a gradient step on weights.
- **Evaluator depends on the task:** a heuristic that flags hallucinated actions (household tasks) and self-generated unit tests (programming) give internal feedback; a binary reward from the environment (question answering) is external feedback.
- **When it helps:** repeated trials on the same or a similar task, a usable failure signal, and a model strong enough to diagnose its own mistakes. It is lightweight (no fine-tuning) and improves within a few trials; plain retrying without a reflection does not.
- **Limitations** (Shinn et al.): it depends on the LLM diagnosing its own mistakes, so a wrong reflection or a wrong self-evaluation (self-written tests that pass wrong code) misleads later trials; the memory must fit in the context window, so only the last few reflections (one to three) are kept; weak models gain nothing; it can get stuck in a local minimum on tasks that need creative exploration; there is no formal guarantee of success.
- **Example:** an agent tries to take a pan from stoveburner 1, "nothing happens", the reflection notes the pan was not there, and the next trial takes it from stoveburner 2.

## Connections

- Fixes a limitation of: [[ReAct]] (no learning from errors)
- A form of: [[Agent Memory]] (episodic, long-term)
- Part of the loop of an: [[LLM Agent]]; lives in its [[Agent Harness]]
- Compared with: [[Self-Refine]] (critique and revise within one attempt)

## Appears In

- [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems]]
- [[AGAI-L01 - Agents, Multiagent Systems and Agentic AI]] (first mention)
- [[AGAI-Paper - Reflexion]]
