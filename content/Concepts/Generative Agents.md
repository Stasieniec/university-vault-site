---
type: concept
aliases: [Generative Agents (Park et al.), generative agent, Smallville, memory stream]
course: [AGAI]
tags: [agents, llm, memory, simulation]
status: complete
---

# Generative Agents

## Definition

> [!definition] Generative agents (Park et al., 2023)
> LLM agents built to produce **believable human behaviour** in a simulated town (25 agents who sleep, work, talk, remember, plan, form relationships and pass on information, in **Smallville**, a sandbox town inspired by The Sims).

Everything is natural language: each agent starts from a one-paragraph identity description, and its plans, actions and memories are sentences. Nothing is trained: the agents are a prompted chat model (gpt-3.5-turbo) with the architecture below, with no reinforcement learning, reward or fine-tuning.

The architecture, as summarised in the Agentic AI course:

$$\text{agent} = \text{model} + \text{memory} + \text{retrieval} + \text{planning} + \text{reflection} + \text{environment}$$

## Intuition

> [!intuition] A diary, a search engine and a habit of thinking things over
> Everything the agent perceives is written into a timestamped diary, the **memory stream**. It is far too long to put in a prompt, so before every decision the agent searches it for the few memories that matter now. Every so often it reads its recent entries and writes down what they mean ("Klaus is dedicated to research"), and each morning it plans its day, adjusting when something unexpected happens.

## Mathematical Formulation

Each memory $m$ is scored for the current query $q$, and the top memories go into the prompt:

$$\text{score}(m \mid q) = \text{recency}(m) + \text{importance}(m) + \text{relevance}(m, q)$$

- $\text{recency}(m)$: exponential decay over the time steps;
- $\text{importance}(m)$: an LLM rates the memory from 1 (mundane) to 10 (poignant);
- $\text{relevance}(m, q)$: cosine similarity of the query and memory embeddings.

(Outside the course material: Park et al. write it as a weighted sum with all weights 1, after rescaling each term to $[0, 1]$; recency decays with the time since the memory was last retrieved, by a factor 0.995 per game hour.)

## Key Properties / Variants

- **Memory stream:** a log of observations, including object states ("desk is idle"), actions, plans, dialogue and reflections. Summarising it is not enough: there is too much, and it is too diverse.
- **Reflection:** retrieve the 100 most recent memories, have the LLM ask 3 questions about them, retrieve memories per question, generate high-level insights, store them back in the stream, where they can be reflected upon again (a tree of abstraction).
- **Planning:** top-down: a rough day plan, recursively decomposed into shorter actions and stored in the memory stream; at each step the agent decides whether to react to an observation and replan.
- **Dialogue:** each utterance is an LLM call with the speaker's status, observation, retrieved context and the dialogue so far; what is said goes into memory (a state transition).
- **Emergence:** nudging one agent to run for mayor and one to plan a Valentine's Day party led to information diffusion (the party news spread from agent to agent), new relationships and coordinated attendance, none of it scripted.
- **Evaluation:** agents were interviewed and human evaluators ranked the believability of their answers. The full architecture was most believable (above human crowdworkers writing in the agents' role); removing reflection, then planning, then observation made agents less believable each time. Typical errors: failed retrieval, embellishment, overly formal speech and overly cooperative agents.
- **Validation:** by human judgment and known phenomena (see [[Simulation Validation]]).

## Connections

- An instance of [[Generative Agent-Based Modelling]], built from [[LLM Agent|LLM agents]]
- Memory and retrieval: [[Agent Memory]], [[Retrieval-Augmented Generation]], [[Dense Retrieval]]
- Reacting to observations resembles [[ReAct]]; its reflection differs from [[Reflexion]] (no failure signal)

## Appears In

- [[AGAI-L12 - Agentic Societies]]
- [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems]] (social simulation example)
