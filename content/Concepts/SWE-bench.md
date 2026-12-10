---
type: concept
aliases: [SWE-bench, SWE-bench Verified, SWE-bench Pro, Software Engineering Benchmark]
course: [AGAI]
tags: [agents, evaluation, coding]
status: complete
---

# SWE-bench

## Definition

> [!definition] SWE-bench (Jimenez et al., ICLR 2024)
> A coding benchmark: given **a codebase and an issue** from a real GitHub repository, a language model is tasked with **generating a patch that resolves the described problem**. It is scored by the **issue resolution rate**.

## Intuition

> [!intuition] Real software work, checked by tests
> Each task is a real GitHub issue in a real project, so the model has to find the relevant code in a large repository and change it correctly. A patch counts as resolving the issue when it passes the repository's tests, so success is checked automatically and no LLM judge is needed. (Outside the course material: the tests are those written for the real fix, plus the existing tests, which must still pass.) Humans select the issues and create and validate the dataset.

## Key Properties / Variants

- **Verified:** human-verified issues, known to be solvable.
- **Pro:** complex, long-horizon tasks.
- **Multilingual:** nine programming languages.
- **Multimodal:** issues that come with screenshots.
- **Sweep** (November 2026): discovery of problems as well as repair.
- **Alternative:** Terminal-Bench.
- Frontier model system cards report several variants side by side ([[Agent Evaluation]]).

## Connections

- A benchmark for: [[Coding Agent]], [[LLM Agent]]
- One kind of outcome evaluation in: [[Agent Evaluation]]
- Contrast with judge-graded benchmarks: [[LLM-as-a-Judge]]

## Appears In

- [[AGAI-L11 - Agentic AI Evaluation]]
