---
type: concept
aliases: [knowledge-based agents, knowledge-based agent, symbolic agent, symbolic agents, symbolic AI agent, logical agent, knowledge base, inference engine]
course: [AGAI]
tags: [agents, logic]
status: complete
---

# Knowledge-Based Agent

## Definition

> [!definition] Knowledge-based (symbolic) agent
> An agent that decides by **reasoning**: it keeps what it knows as **sentences** (axioms) in a formal language in a **knowledge base (KB)**, which holds domain-specific content, and uses a separate **inference engine** of domain-independent algorithms to derive what follows from them, including what to do. Reasoning in symbolic AI is inference in a knowledge base.

The separation is the point: the designer "only" specifies what the agent knows and what its goals are, and the same inference engine works for any domain.

## Intuition

> [!intuition] Write down the world, then let logic do the thinking
> Instead of programming the agent's behaviour, you describe its world and its goals, and a general reasoner works out the behaviour. The catch is in the "only": describing the world well enough is the hard part.

A knowledge-based agent is meant to:
1. deduce, as far as possible, the state of the world from its percept history;
2. keep track of the world efficiently, without revisiting the whole percept history for each inference;
3. use logical inference to construct plans guaranteed to achieve its goals.

## Mathematical Formulation

The core relation is **entailment**. Semantics gives each sentence a truth value in every possible world (model), and

$$KB \models \alpha \iff \alpha \text{ is true in every world in which } KB \text{ is true}$$

where:
- $KB$: the knowledge base, the conjunction of all its sentences
- $\alpha$: a query sentence
- $\models$: "entails" (follows logically from)

**Logical inference** applies this definition to derive conclusions. Two families of inference engines:
- **Model checking** enumerates all models and checks $\alpha$ in each one where $KB$ holds (exponential in the number of propositions).
- **Theorem proving** searches for a proof from $KB$ to $\alpha$; it can be more efficient because a proof can ignore irrelevant propositions.

**Planning by inference:** build a sentence with the initial state, the possible actions and the goal; give it and the KB to a solver; distil the plan from the resulting model. (From outside the lecture: actions are written as propositions with time steps, and the actions true in the solver's model, in time order, are the plan.)

## Key Properties / Variants

- **Knowledge representation challenge:** represent all relevant aspects of the environment needed to decide, but no more. Designers must judge how detailed to be.
- **Frame problem:** axioms describe what actions change; what remains unchanged is not represented.
- **Qualification problem:** rules about actions have exceptions, and specifying all of them is not feasible.
- **Belief state:** the agent tracks the set of all possible current states of the world (see [[Belief State]] for the probabilistic version).
- **Grounding:** Onnes's open question, how do we know that what is in the KB is true in the real world? She points at the agent's sensors and at learning rules as candidate links.
- **Under uncertainty** ([[Partial Observability|partial observability]], nondeterministic actions), the KB becomes a probability distribution queried with Bayes' rule, and the agent chooses by maximum expected utility (decision theory = probability theory + utility theory).
- **Strengths:** strong reasoning, interpretable. **Weakness:** fragile in new settings. Subsymbolic agents, which learn implicit knowledge from data and map percepts to actions with learned functions, have the opposite profile.

## Connections

- A design for the agent program of an [[Intelligent Agent]]; aims to be a [[Rational Agent]] by reasoning logically.
- Its mind can be described with the [[BDI Model]] or the [[CAES Model]].
- Contrasted with subsymbolic (learned, neural) agents; whether an [[LLM Agent]] combines the two is an open question.

## Appears In

- [[AGAI-L07a - How Agents Decide]]
