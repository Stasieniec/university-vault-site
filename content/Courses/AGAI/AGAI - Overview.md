---
type: moc
course: 5204AGAI6Y
tags: [moc]
status: active
canvas_id: 59984
canvas_url: https://canvas.uva.nl/courses/59984
exam_date: 2026-12-18
---

# Agentic Artificial Intelligence - Overview

> **Course:** Agentic Artificial Intelligence (5204AGAI6Y), 2026/27 Semester 1, Period 2. First year the course runs.
> **Programme:** MSc Artificial Intelligence, UvA
> **Credits:** 6 EC
> **Coordinator:** Fernando P. Santos (f.p.santos@uva.nl)
> **Teaching team:** Fernando Santos, Annet Onnes, Ece Erdem, Roman Chiva Gil, Dimitris Michailidis, Madhura Pawar, Alexandre Pires
> **Lectures:** Tuesdays and Thursdays 15:00-16:45
> **Werkcollege (lab):** Wednesdays. Stas: Group 5, 13:00-14:45, SP G2.13 (lab TA Dimitris Michailidis)
> **Exams:** midterm Fri 2026-11-20 13:00-15:00 (30%), final Fri 2026-12-18 13:00-15:00 (40%), resit Wed 2027-02-10 13:00-15:00. Both exam structures below.

## What the course is about

Three parts, each building on the last:

1. **Simple agents.** Reflex agents with tiny action spaces, and the complex dynamics they produce together: game theory (normal-form games, equilibria), social dilemmas, populations of agents and evolutionary game theory.
2. **Learning agents.** Reinforcement learning, multi-agent RL (MARL), deep MARL. Learning agents already show problems that LLM agents have (reward hacking), RL is used to train LLM agents, and some RL algorithms (AlphaZero) inspired techniques for LLM reasoning.
3. **Agentic systems.** LLM-based agents: reasoning, memory, tools, reflection, multi-agent architectures and orchestration, protocols, evaluation and benchmarks, simulacra of human behaviour, coding agents, and the risks of advanced multi-agent systems.

## Assessment

| Component | Weight | Dates | Notes |
|---|---|---|---|
| Midterm exam | 30% | Fri 20 Nov, 13:00-15:00 | Structure below. Mock exam and solutions on Canvas (Modules > Week 3, Midterm structure) |
| Final exam | 40% | Fri 18 Dec, 13:00-15:00 | Structure below. Mock exam and solutions on Canvas (Modules > Week 7, Exam structure) |
| Assignment 1: multi-agent RL | 15% | out Mon 2 Nov, due Fri 13 Nov 23:59 | Team of 4 |
| Assignment 2: personal assistants and agentic societies | 15% | out Tue 24 Nov, due Mon 7 Dec 23:59 (moved from Fri 4 Dec) | Team of 4, uses LLM API keys. Baseline notebook `Assignment2-baseline.ipynb` in Modules > Week 5 |
| Resit | | Wed 10 Feb 2027, 13:00-15:00 | |

- **Teams of 4**, all in the same werkcollege group. Formed on Canvas by Tue 27 Oct.
- **Labs are not graded.** They are open-ended notebooks: predict and justify, run, explain, modify. No coding questions; the questions ask for interpretation and evidence. A wrong prediction you can explain later is worth more than a lucky guess. Treated by the lecturer as the best practice for the midterm.
- **AI use is allowed**, with two conditions: you stay responsible for the analysis, and you are transparent about how you used it.
- **API keys** for LLMs come through UvA AI Chat, with a fixed budget per student. Needed for the labs in weeks 4-7 and Assignment 2.

## Midterm structure

Two hours, closed book, 100 points; the grade is points divided by 10, pass 5.5. Multiple-choice questions with round boxes have one answer; square boxes may have several. Open questions ask for a short justification. Content runs up to week 3.

| Part | Questions | Material |
|---|---|---|
| Game theory and evolutionary game theory | 5 MC, 1 open | Lecture 2, Lab 1, MARL book 3.1-3.4, 4.1, 4.2, 4.4, 4.7-4.9 |
| Multi-agent RL | 5 MC, 1 open | Lecture 3, Lab 2, MARL book Ch 2 and 5 |
| Deep RL | 7 MC, 1 open | Lecture 4, Lab 2, MARL book Ch 8 |
| Deep MARL | 8 MC, 1 open | Lectures 5 and 6, Lab 2, MARL book Ch 9 |
| Assignment 1 | 1 open | Your own Blue agent: which Red agent it does well against, which algorithm you chose |

**Prep page: [[AGAI - Midterm Prep]].** Every topic in one short page, with the mock's open questions answered. Each lecture and lab note up to Lecture 6a holds its part of the mock in its exam questions.

## Final exam

Fri 18 Dec, 13:00-15:00, 40%. Two hours, closed book, 100 points, grade = points divided by 10. The pass mark of 5.5 applies to the weighted average of both exams (midterm 0.3, final 0.4), so the final counts even after a midterm below 5.5. Structure and mock published on Canvas on 10 Dec (Modules > Week 7, Exam structure).

| Topic | Questions | Material | Notes |
|---|---|---|---|
| Reasoning | 3 MC, 1 open | Lecture 7, Labs 3 and 4; chain-of-thought, Self-Refine, Tree of Thoughts papers | [[AGAI-L07b - Reasoning in LLMs\|L7b]], [[AGAI-L07a - How Agents Decide\|L7a]] |
| Memory | 3 MC, 1 open | Lecture 8, Lab 3 | [[AGAI-L08 - Tools, Memory and Planning\|L8]], [[AGAI-Lab03 - Reasoning, Memory and Tools\|Lab 3]] |
| Tools | 3 MC, 1 open | Lectures 8 and 10, Lab 3; Toolformer | [[AGAI-L08 - Tools, Memory and Planning\|L8]], [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems\|L10]] |
| Agent loops and planning | 3 MC, 1 open | Lectures 8 and 10, Lab 4; ReAct, Reflexion | [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems\|L10]], [[AGAI-Paper - ReAct\|ReAct]], [[AGAI-Paper - Reflexion\|Reflexion]], [[AGAI-Lab04 - Agent Loops and Multi-Agent Systems\|Lab 4]] |
| RAG | 2 MC | Lecture 9; Search-R1 | [[AGAI-L09 - Agentic Retrieval\|L9]] |
| Multi-agent systems | 2 MC, 1 open | Lecture 10, Lab 4; Cemri et al. (why multi-agent systems fail) | [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems\|L10]] |
| Evaluation | 2 MC | Lecture 11; AI Agents That Matter, The Leaderboard Illusion, Holistic Agent Leaderboard | [[AGAI-L11 - Agentic AI Evaluation\|L11]] |
| Agent societies | 3 MC | Lecture 12; Generative Agents, OASIS | [[AGAI-L12 - Agentic Societies\|L12]] |
| Coding agents | 2 MC, 1 open | Lecture 13, Lab 5; mini-swe-agent | [[AGAI-L13a - Coding Agents\|L13a]], [[AGAI-Lab05 - Coding Agents and Exam Revision\|Lab 5]] |
| Risks and governance | 2 MC | Lectures 13 and 14; OpenAI's Hugging Face incident report | [[AGAI-Reading - Hugging Face Incident\|Hugging Face incident]], [[AGAI-L13b - Governance of Agentic Processes\|L13b]] |
| Assignment 2 | 1 open | Your own harness | [[AGAI - Final Prep#Assignment 2\|Final prep]] |

Not on the final: Lecture 1, Russell and Norvig Ch 2, Sileno's guest lecture (Lecture 6b) and all midterm material. Their uvarena banks are retired (reversible in the YAML).

**Prep page: [[AGAI - Final Prep]].** Every topic on one page, with the mock's open questions answered. Each lecture note holds its mock questions, verbatim with the official key, in its exam questions.

## Readings

- Russell and Norvig, *Artificial Intelligence: A Modern Approach* (4th ed., 2022), Chapter 2, for Lecture 1.
- Shoham and Leyton-Brown, *Multiagent Systems* (2008).
- Albrecht, Christianos and Schäfer, *Multi-Agent Reinforcement Learning* (MIT Press, 2024).
- Recent papers and the slides matter most (ReAct, Generative Agents, AutoGen and others). No need to buy the books.

---

## Weekly Schedule

| Week | Dates | Lectures | Werkcollege | Due |
|---|---|---|---|---|
| 1 | 26-30 Oct | Course intro, overview of agents and MAS; game theory, population dynamics, evolutionary game theory | Lab 1: game theory, evolutionary game theory, RL | |
| 2 | 2-6 Nov | Reinforcement learning and intro to MARL (Roman); equilibrium selection and MARL; deep RL and deep MARL | Lab 2: multi-agent deep RL | A1 out |
| 3 | 9-13 Nov | Multi-agent deep RL in practice; examples of MARL; transition to agentic systems (Giovanni) | Support for Assignment 1 | A1 due Fri 13 Nov |
| 4 | 16-20 Nov | How do agents decide? (Annet Onnes); reasoning in LLMs; tools, memory and planning | Lab 3: reasoning, memory and tools | Midterm Fri 20 Nov |
| 5 | 23-27 Nov | Agentic retrieval (Evangelos Kanoulas); ReAct, Reflexion, MCP, multi-agent systems and A2A | Lab 4: agent loops and multi-agent systems | A2 out Tue 24 Nov |
| 6 | 30 Nov-4 Dec | Agentic AI evaluations (Tue 1 Dec); agentic AI social simulations (Dimitris Michailidis, Thu 3 Dec) | Assignment 2 only, no notebook | A2 due Mon 7 Dec |
| 7 | 7-11 Dec | Coding agents; governance of agentic processes and the Paprika framework (guest, Andrea Marino); the Hugging Face incident; agentic AI risks and compliance (guest, Rodrigo Sarroeira, Humanos); wrap-up | Lab 5: coding agents and exam revision | |
| 8 | 14-18 Dec | | | Final exam |

### Week 1: Agents, games and populations

| | Topic | Notes |
|---|---|---|
| L1 (Tue 27 Oct) | Course intro; agents, multi-agent systems and LLM agents | [[AGAI-L01 - Agents, Multiagent Systems and Agentic AI]] |
| Reading | Russell and Norvig Ch 2, Intelligent Agents | [[AGAI-Book Ch2 - Intelligent Agents]] |
| Lab 1 (Wed 28 Oct) | Simple agents, complex dynamics: Nash equilibria, social dilemmas, repeated games, replicator dynamics, signalling, reward hacking | [[AGAI-Lab01 - Simple Agents, Complex Dynamics]] |
| L2 (Thu 29 Oct) | Game theory and solution concepts; populations of agents (evolutionary game theory) | [[AGAI-L02 - Game Theory and Population Dynamics]] |
| Reading | Albrecht, Christianos and Schäfer, *Multi-Agent Reinforcement Learning*, Ch 3 (games) and Ch 4 (solution concepts) | Covered inside the Lecture 2 note |

### Week 2: Learning agents and multi-agent RL

| | Topic | Notes |
|---|---|---|
| L3 (Tue 3 Nov) | RL recap (MDPs, Bellman equations, value iteration, Q-learning, learning parameters); intro to MARL: stochastic games, payoff structures, non-stationarity, credit assignment, equilibrium selection, independent learning | [[AGAI-L03 - Intro to Multi-Agent Reinforcement Learning]] |
| Lab 2 (Wed 4 Nov) | Learning agents: independent Q-learners in matrix games, the Coin Game, state explosion, PPO | [[AGAI-Lab02 - Learning Agents]] |
| L4 (Thu 5 Nov) | Deep RL: function approximation, DQN (replay buffer, target network), policy gradients (REINFORCE, A2C, PPO); intro to deep MARL: training modes (CTCE, DTDE, CTDE), independent DQN and independent policy gradients | [[AGAI-L04 - Deep RL and Intro to Deep MARL]] |
| Reading | MARL book Ch 5-9, suggested for weeks 2 and 3 | |

### Week 3: Deep MARL and the transition to agentic systems

| | Topic | Notes |
|---|---|---|
| L5 (Tue 10 Nov) | Deep MARL part II: CTDE with actor-critic, value decomposition (IGM, VDN, QMIX), agent modelling and opponent shaping, parameter and experience sharing, MCTS and self-play | [[AGAI-L05 - Deep MARL, Part II]] |
| Lab 3 (Wed 11 Nov) | No notebook: support for Assignment 1 | |
| L6 part 1 (Thu 12 Nov) | From deep MARL to reasoning: MCTS in Go, AlphaGo, AlphaGo Zero and AlphaZero, population-based training, PSRO, the AlphaStar league, RL and LLMs | [[AGAI-L06a - From Deep MARL to Reasoning]] |
| L6 part 2 (Thu 12 Nov) | Guest lecture, Giovanni Sileno: what makes something an agent (stances, weak agency, BDI, the CAES model), and whether a tool-using chatbot is one | [[AGAI-L06b - What Would Make a Chatbot an Agent]] |
| Reading | MARL book Ch 9 | Covered inside the Lecture 5 note |

### Week 4: How agents decide, reasoning, tools and memory

| | Topic | Notes |
|---|---|---|
| L7a (Tue 17 Nov) | Guest part, Annet Onnes: symbolic (knowledge-based) agents, logic and entailment, representing the world, decisions under uncertainty, subsymbolic and hybrid agents | [[AGAI-L07a - How Agents Decide]] |
| L7 (Tue 17 Nov) | Reasoning in LLMs: scaling laws and test-time compute, CoT and its variants, self-refine, self-consistency, best-of-N, tree of thoughts, distillation, DeepSeek-R1 and GRPO | [[AGAI-L07b - Reasoning in LLMs]] |
| Lab 3 (Wed 18 Nov) | Prompting for reasoning, memory strategies, LangGraph checkpointers and stores, tool schemas and MCP on the Coin House | [[AGAI-Lab03 - Reasoning, Memory and Tools]] |
| L8 (Thu 19 Nov) | Tools, memory and planning: memory types, short-term strategies, long-term memory, context engineering, tool calling, Toolformer, MCP, planning and ReAct | [[AGAI-L08 - Tools, Memory and Planning]] |

### Week 5: Agentic retrieval, agent loops and multi-agent systems

| | Topic | Notes |
|---|---|---|
| L9 (Tue 24 Nov) | Guest lecture, Evangelos Kanoulas: RAG and its limits, search agents trained with RL (SEARCH-R1), PPO and GRPO with a search engine | [[AGAI-L09 - Agentic Retrieval]] |
| Lab 4 (Wed 25 Nov) | ReAct in a smart-home assistant, MCP over JSON-RPC, multi-agent systems and A2A agent cards | [[AGAI-Lab04 - Agent Loops and Multi-Agent Systems]] |
| L10 (Thu 26 Nov) | ReAct, Reflexion, MCP; multi-agent systems (orchestration, CAMEL, MetaGPT), the A2A protocol, harnesses and Assignment 2 | [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems]] |
| Reading | Yao et al., ReAct (ICLR 2023) | [[AGAI-Paper - ReAct]] |
| Reading | Shinn et al., Reflexion (NeurIPS 2023) | [[AGAI-Paper - Reflexion]] |

### Week 6: Evaluation and agentic societies

| | Topic | Notes |
|---|---|---|
| L11 (Tue 1 Dec) | Evaluating agents: public benchmarks by domain, outcome, process and reliability (pass@k, pass^k), human evaluation and LLM-as-a-judge, multi-agent evaluation and why multi-agent systems fail, critiques of leaderboards | [[AGAI-L11 - Agentic AI Evaluation]] |
| Lab (Wed 2 Dec) | Assignment 2 only, no notebook | |
| L12 (Thu 3 Dec) | Guest lecture, Dimitris Michailidis: agentic societies, from agent-based models to generative agents, Social Simulacra, Generative Agents, Concordia, social network simulations (S³, OASIS), personas and their failure modes, verification and validation | [[AGAI-L12 - Agentic Societies]] |

### Week 7: Real-world applications and wrap-up

| | Topic | Notes |
|---|---|---|
| L13a (Tue 8 Dec) | Coding agents: what is and isn't one (static workflows, AlphaCode, Agentless), a short history, SWE-agent and the agent-computer interface, mini-SWE-agent dissected, comparison with Claude Code, Codex and OpenCode | [[AGAI-L13a - Coding Agents]] |
| L13b (Tue 8 Dec) | Guest lecture, Andrea Marino: governance of agentic processes, Petri nets and normative monitoring, the Paprika framework, adaptive multi-agent systems | [[AGAI-L13b - Governance of Agentic Processes]] |
| Lab 5 (Wed 9 Dec) | mini-swe-agent: the agent loop, switching reasoning and memory, then MCP, multi-agent and evaluation revision questions | [[AGAI-Lab05 - Coding Agents and Exam Revision]] |
| L14 (Thu 10 Dec) | The Hugging Face incident; guest part by Rodrigo Sarroeira (Humanos) on agentic AI risks and compliance; course wrap-up | Slides not on Canvas yet. Reading: [[AGAI-Reading - Hugging Face Incident]] |

---

## Status

| Note | Status |
|---|---|
| [[AGAI-L01 - Agents, Multiagent Systems and Agentic AI]] | complete |
| [[AGAI-Book Ch2 - Intelligent Agents]] | complete |
| [[AGAI-Lab01 - Simple Agents, Complex Dynamics]] | complete |
| [[AGAI-L02 - Game Theory and Population Dynamics]] | complete |
| [[AGAI-L03 - Intro to Multi-Agent Reinforcement Learning]] | complete |
| [[AGAI-Lab02 - Learning Agents]] | complete |
| [[AGAI-L04 - Deep RL and Intro to Deep MARL]] | complete |
| [[AGAI-L05 - Deep MARL, Part II]] | complete |
| [[AGAI-L06a - From Deep MARL to Reasoning]] | complete |
| [[AGAI-L06b - What Would Make a Chatbot an Agent]] | complete |
| [[AGAI - Midterm Prep]] | complete |
| [[AGAI-L07a - How Agents Decide]] | complete |
| [[AGAI-L07b - Reasoning in LLMs]] | complete |
| [[AGAI-Lab03 - Reasoning, Memory and Tools]] | complete |
| [[AGAI-L08 - Tools, Memory and Planning]] | complete |
| [[AGAI-L09 - Agentic Retrieval]] | complete |
| [[AGAI-Lab04 - Agent Loops and Multi-Agent Systems]] | complete |
| [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems]] | complete |
| [[AGAI-Paper - ReAct]] | complete |
| [[AGAI-Paper - Reflexion]] | complete |
| [[AGAI-L11 - Agentic AI Evaluation]] | complete |
| [[AGAI-L12 - Agentic Societies]] | complete |
| [[AGAI-Lab05 - Coding Agents and Exam Revision]] | complete |
| [[AGAI-L13a - Coding Agents]] | complete |
| [[AGAI-L13b - Governance of Agentic Processes]] | complete |
| [[AGAI-Reading - Hugging Face Incident]] | complete |
| [[AGAI - Final Prep]] | complete |

---

## Concept Index

**Agents:** [[Intelligent Agent]] · [[Rational Agent]] · [[Task Environment]] · [[Agent Program]] · [[Multi-Agent System]]

**LLM agents:** [[LLM Agent]] · [[ReAct]] · [[Reflexion]] · [[Agent Harness]] · [[Agent Memory]] · [[Tool Calling]] · [[Toolformer]] · [[Model Context Protocol (MCP)]] · [[Agent2Agent Protocol (A2A)]] · [[Large Language Models (LLM)]] · [[Coding Agent]]

**Reasoning:** [[Chain-of-Thought Prompting]] · [[In-Context Learning]] · [[Self-Consistency]] · [[Self-Refine]] · [[Tree of Thoughts]] · [[Test-Time Compute Scaling]] · [[Scaling Laws]] · [[DeepSeek-R1]] · [[GRPO]]

**Retrieval:** [[Retrieval-Augmented Generation]] · [[Agentic Search]] · [[Self-RAG]] · [[SEARCH-R1]] · [[Dense Retrieval]] · [[BM25]]

**Evaluation:** [[Agent Evaluation]] · [[SWE-bench]] · [[LLM-as-a-Judge]]

**Agentic societies:** [[Generative Agent-Based Modelling]] · [[Generative Agents]] · [[Simulation Validation]]

**Governance of agentic processes:** [[Petri Net]] · [[Conformance Checking]]

**Symbolic agents:** [[Knowledge-Based Agent]] · [[Belief State]]

**Game theory and populations:** [[Normal-Form Game]] · [[Stochastic Game]] · [[Best Response]] · [[Social Dilemma]] · [[Nash Equilibrium]] · [[Pareto Optimality]] · [[Prisoner's Dilemma]] · [[Stag Hunt]] · [[Repeated Game]] · [[Replicator Dynamics]]

**Rewards and learning:** [[Reward Hacking]] · [[Reward Signal]] · [[Value Iteration]] · [[Markov Decision Process]] · [[Reinforcement Learning]] · [[Q-Learning]] · [[Epsilon-Greedy Policy]] · [[Softmax Policy]]

**Deep RL:** [[Deep Reinforcement Learning]] · [[Function Approximation]] · [[Deep Q-Network (DQN)]] · [[Experience Replay]] · [[Target Network]] · [[Policy Gradient Methods]] · [[REINFORCE]] · [[Actor-Critic]] · [[Advantage Actor-Critic (A2C)]] · [[PPO]]

**Multi-agent RL:** [[Independent Learning]] · [[Multi-Agent Credit Assignment]] · [[Independent DQN]] · [[Centralised Training with Decentralised Execution]] · [[Individual-Global-Max Property]] · [[Value Decomposition Networks (VDN)]] · [[QMIX]] · [[Agent Modelling]] · [[Parameter Sharing]] · [[Policy Space Response Oracles (PSRO)]] · [[Monte Carlo Tree Search (MCTS)]] · [[AlphaGo Zero]] · [[Self-Play]] · [[Population-Based Training]]

**Agency:** [[Intentional Stance]] · [[Agent-Based Modelling]] · [[BDI Model]] · [[CAES Model]]
