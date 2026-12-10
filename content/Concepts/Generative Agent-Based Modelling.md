---
type: concept
aliases: [GABM, generative agent-based modeling, generative ABM, agentic societies, agentic society, generative social simulation, LLM-based agent-based modelling]
course: [AGAI]
tags: [agents, llm, simulation]
status: complete
---

# Generative Agent-Based Modelling

## Definition

> [!definition] Generative agent-based modelling (GABM)
> [[Agent-Based Modelling]] in which each agent's behavioural rule $f$ is replaced by an LLM policy $\pi$ conditioned on a **persona**, a text description of who the agent is. The field started officially in 2023 and goes by many names: agentic societies, generative social simulation, LLM-based agent-based modelling, *in silico* social science.

## Intuition

> [!intuition] From maths to text
> In Schelling's model an agent moves when the share of other-group neighbours reaches a threshold $\tau$. In a generative model the agent is told "You are a resident of Schelling City. You like to be surrounded by like-minded people, but you also like to listen to other opinions", and the LLM decides what that means, using what it learned from human text. Nobody writes rules or reward functions anymore, which is what makes it both powerful and dangerous.

$$a = f(o; \tau) \quad\longrightarrow\quad a \sim \pi_{\text{LLM}}(\cdot \mid \text{persona}, o)$$

## Key Properties / Variants

- **Against orchestration:** multi-agent orchestration coordinates agents to finish a specific task; social simulation lets agents interact through an environment to generate possible outcomes.
- **Systems:** Social Simulacra (2022, one model generates personas, posts and replies), [[Generative Agents]] (2023, memory, retrieval, reflection, planning), Concordia (2023, a Game Master agent runs the environment and keeps grounded variables), S³ (2023, real social network users and follow graph), OASIS (2024, X and Reddit with up to a million agents and a recommender feed; it found group polarisation, stronger with uncensored models, agents more susceptible to the herd effect than people, misinformation drawing more posts than official news, and stronger group dynamics and more diverse opinions in larger groups).
- **What determines the outcome:** the foundation LLM, agent design, interaction structure, environment, and simulation mechanics (time, activation, scale, randomness).
- **Known failure modes of personas:** flattening (too little variance within a group), essentialization (person ≈ stereotype of identity), matching means while hiding variation and correlations, generative exaggeration (more context, more polarised and toxic agents), homophily overestimation in generated networks.
- **Validation** is the central open problem: see [[Simulation Validation]].

## Connections

- Generalises: [[Agent-Based Modelling]]
- Agents: [[LLM Agent]], [[Generative Agents]]; many agents: [[Multi-Agent System]]
- Social network versions involve [[Recommender System|recommenders]] and echo chambers

## Appears In

- [[AGAI-L12 - Agentic Societies]]
