---
type: concept
aliases: [LLM as a judge, LLM-as-a-judge, LLM judge, LLM-as-judge, automated evaluation]
course: [AGAI]
tags: [llm, evaluation, agents]
status: complete
---

# LLM-as-a-Judge

## Definition

> [!definition] LLM-as-a-judge
> One AI agent or model **evaluates the output or execution of another model against predefined criteria**.

Typical criteria: answer correctness and relevance; completeness and instruction following; reasoning quality; evidence grounding; process and trajectory quality.

## Intuition

> [!intuition] When there is no answer key
> Outcome evaluation is easy to automate when success can be checked: tests pass, the environment is in the right state, a short answer matches. Free-form answers, preferences, reasoning quality and agent trajectories have no single right answer to compare against. A human could judge them but is slow and expensive; an LLM judge applies the same criteria at scale.

## Key Properties / Variants

- **Where it is used:** where answers are free-form or semantic, or the process is graded: Humanity's Last Exam (free-form answers), LongMemEval (semantic correctness), Agent's Last Exam (qualitative task evaluation against expert rubrics), TRACE (trajectory quality), AgentProcessBench (step correctness against human labels), some BFCL variants. Benchmarks checked by tests, state or exact answers ([[SWE-bench]], WebArena, OSWorld, GAIA) use none.
- **For:** cheap and fast, scales to thousands of outputs and long trajectories, grades free-form text.
- **Against:** it is itself a stochastic LLM, so it can be wrong, inconsistent or swayed by confident or long answers (outside the course material: known biases include position, length and preferring its own model family).
- **Validation:** trust a judge only after checking it against human labels. In MAST (Multi-Agent System Failure Taxonomy, Cemri et al.), humans built and validated a failure taxonomy for multi-agent systems; an o1 judge then agreed with the human labels with high accuracy and was used to annotate far more traces.
- **Human alternative:** Chatbot Arena, where people vote between two anonymous models' responses.

## Connections

- Part of: [[Agent Evaluation]]
- Uses an: [[Large Language Models (LLM)|LLM]]
- Related: the evaluator module of [[Reflexion]], which can also be an LLM

## Appears In

- [[AGAI-L11 - Agentic AI Evaluation]]
