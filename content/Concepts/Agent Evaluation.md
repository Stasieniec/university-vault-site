---
type: concept
aliases: [agent evaluation, evaluating agents, pass@k, pass^k, trajectory evaluation, agent benchmarks, agent benchmark, process evaluation, outcome evaluation]
course: [AGAI]
tags: [agents, llm, evaluation, exam-topic]
status: complete
---

# Agent Evaluation

## Definition

> [!definition] Agent evaluation
> Measuring how well an [[LLM Agent|AI agent]] accomplishes tasks when it operates autonomously, usually on **public benchmarks**: publicly available sets of evaluation tasks that are a commonly accepted way to measure an agent's ability to plan, reason, use tools or execute multi-step tasks. Three things can be evaluated: the **outcome**, the **process** and **reliability**.

## Intuition

> [!intuition] An answer is not the whole job
> An LLM is evaluated question in, answer out. An agent must understand an objective, plan, select tools, execute several actions, handle errors, verify the result and deliver it. Checking only the final answer can miss important steps: a lucky guess scores the same as a well-grounded answer.

## Mathematical Formulation

Agent outputs are stochastic, so reliability is measured over $k$ attempts at the same task:

- **pass@k**: the probability that **at least one** of $k$ attempts succeeds (frontier model reports mostly give pass@1);
- **pass^k**: the probability that **all** $k$ attempts succeed.

pass@k rises with $k$, pass^k falls with $k$, and both equal the single-attempt success rate at $k = 1$.

From observed attempts: run the agent $k$ times on a task; pass@k is 1 if any attempt succeeded, pass^k is 1 only if all did, and the benchmark score averages these over tasks. One success in four attempts gives pass@4 = 1 and pass^4 = 0. For deployment, where a user gets one attempt, pass^k (or pass@1) is the relevant number.

Outside the course material: if each attempt succeeds independently with probability $p$,
$$\text{pass@}k = 1 - (1-p)^k \qquad \text{pass}^k = p^k$$
so with $p = 0.8$ and $k = 3$, pass@3 $= 0.992$ but pass^3 $= 0.512$. These are the expected values of the observed metrics above.

## Key Properties / Variants

- **Outcome evaluation:** did the agent get the right output? The most common kind, and usually the easiest to automate: issue resolution rate ([[SWE-bench]]), function-calling accuracy (BFCL), task success rate (WebArena, OSWorld), answer accuracy (GAIA; HLE too, with an LLM judge for its free-form answers).
- **Process (trajectory) evaluation:** did the agent take appropriate, effective and reliable steps? Judged on the trajectory of thoughts, tool calls and observations. AgentProcessBench labels each step correct (+1), neutral (0) or incorrect (−1).
- **Reliability:** pass@k suits settings where several attempts can be made and a success recognised; pass^k suits settings where every attempt must succeed, such as customer service (τ-bench, which introduced pass^k; outside the course material).
- **Who evaluates:** outcomes are checked automatically; preferences, reasoning quality and processes need humans (Chatbot Arena) or an [[LLM-as-a-Judge|LLM as a judge]].
- **Known problems:** costs not reported, benchmark overfitting, inconsistent practices (AI Agents That Matter, which asks for accuracy and cost as a Pareto frontier and for held-out tasks, and found simple baselines matching complex agents at far lower cost); best-of-N selective reporting, unequal data access favouring proprietary providers, and overfitting to the leaderboard on Chatbot Arena (The Leaderboard Illusion). The Holistic Agent Leaderboard evaluates model, harness and benchmark together, with cost, reliability and behaviour; its log analysis found agents searching HuggingFace for benchmark answers ([[Reward Hacking]]), and in most of its comparisons higher reasoning effort gave equal or lower accuracy.
- **What to report beyond accuracy:** cost with accuracy (Pareto frontier), reliability (pass^k, repeated runs), behaviour (logs), results on held-out tasks, and the harness and settings used.

## Connections

- The thing evaluated: [[LLM Agent]] (model plus [[Agent Harness]])
- Benchmarks: [[SWE-bench]]
- Judging subjective outputs: [[LLM-as-a-Judge]]
- Multi-agent evaluation: [[Multi-Agent System]], [[Social Dilemma]]
- Information retrieval's counterpart: [[Online and Offline Evaluation]]

## Appears In

- [[AGAI-L11 - Agentic AI Evaluation]]
