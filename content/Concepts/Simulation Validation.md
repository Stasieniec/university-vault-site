---
type: concept
aliases: [validation of simulations, verification and validation, equifinality, PIMMUR, PIMMUR principles]
course: [AGAI]
tags: [simulation, evaluation, exam-topic]
status: complete
---

# Simulation Validation

## Definition

> [!definition] Validation (of a simulation model)
> Ensuring that the model has sufficient accuracy **for its intended application**. There is no "valid simulation", only a valid simulation for a specific purpose, under specific conditions.

The related terms: **evaluation** is the umbrella term (a well-defined set of tests or metrics checking that the system meets specific criteria); **verification** ensures the software correctly implements the conceptual model and runs without errors; **calibration** chooses the parameters that best fit observed data; **robustness** asks whether the result survives different runs, models, prompts and settings. A simulation can be verified, calibrated and robust and still be an invalid model of humans.

## Intuition

> [!intuition] Built right is not the same as the right model
> In the standard phrasing (not from the course slides), verification asks "did we build the model right?" and validation "did we build the right model?". A perfectly coded simulation of a society can still be wrong about people.

## Key Properties / Variants

- **Levels:** representation (personas), individual (decision mechanism), interactions (connections, information flow), macro-level outcomes (polarisation, information propagation). Accuracy at one level does not guarantee accuracy at another.
- **Equifinality:** different mechanisms can produce the same aggregate outcome (a homophily parameter and a recommender system can both reproduce polarisation), so matching the aggregate does not validate the mechanism. For LLM agents this may be unaddressable, because their components cannot be mechanistically falsified.
- **Approaches in use:** human judgment, known phenomena, comparison with other models, real data, internal consistency.
- **Evidence must match the claim:** looks believable supports "outputs are plausible"; matching the average supports "aggregate statistic reproduced"; matching distributions, individuals or dynamics supports claims about the population, specific people or the process; predicting held-out data supports generalisation; only predicting an intervention may support counterfactual claims.
- **Minimal requirement:** purpose alignment (what exactly is claimed?), external grounding (what real-world evidence tests it?), robustness (does it survive reasonable changes?).
- **PIMMUR principles** for LLM societies, so phenomena emerge instead of being hard-coded: Profile heterogeneity, Interaction, Memory, Minimal control, Unawareness, Realism.
- **Use decides the bar:** exploration (world building, hypothesis generation) needs less validation; decision-making (policy prediction, replacing human experiments) needs strong validation.

## Connections

- The central open problem of agentic societies ([[Generative Agent-Based Modelling]]); classic [[Agent-Based Modelling]] needs validation too
- Evaluating agents on tasks instead of as models of people: [[Agent Evaluation]]

## Appears In

- [[AGAI-L12 - Agentic Societies]]
