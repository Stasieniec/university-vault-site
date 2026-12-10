---
type: lecture
course: 5204AGAI6Y
week: 5
lecture: 10
date: 2026-11-26
book_sections: []
topics:
  - "[[ReAct]]"
  - "[[Reflexion]]"
  - "[[Model Context Protocol (MCP)]]"
  - "[[Multi-Agent System]]"
  - "[[Agent2Agent Protocol (A2A)]]"
  - "[[Agent Harness]]"
  - "[[LLM Agent]]"
status: complete
---

# AGAI-L10: ReAct, Reflexion, MCP and Multi-Agent Systems

> [!abstract] In short
> How does an LLM agent decide which tools to use, in what order, and how does it do better after failing? [[ReAct]] interleaves reasoning with tool calls, so each thought is grounded in what the last tool returned and a surprising observation changes the next step. [[Reflexion]] turns a failed attempt into a lesson in words, kept in memory for the next attempt, with the weights unchanged. The [[Model Context Protocol (MCP)|Model Context Protocol (MCP)]] standardises how an agent reaches its tools.
>
> Several agents can specialise, work in parallel and check each other, yet often gain little over one: Cemri et al.'s taxonomy, MAST, classifies why. CAMEL and MetaGPT organise agents by roles; the [[Agent2Agent Protocol (A2A)|Agent2Agent protocol (A2A)]] lets agents of different organisations talk. Everything around the model is the [[Agent Harness|harness]].
>
> Mock final: Q12 to Q14 (agent loops) and Q17 to Q19 (multi-agent systems).

## Planning: which tools, in what order

Reasoning, memory and tools (see [[AGAI-L08 - Tools, Memory and Planning|Lecture 8]]) come together in **planning**: deciding which tools and which information an [[LLM Agent|LLM agent]] needs, and in what order, to achieve a goal.

Take the request *book a hotel in Paris within €20 per night.* There are three ways to handle it.

**A plan without actions** (open-loop planning, as in Lab 3: the plan is written once and never checked against the world). The model writes that €20 per night "*might* be too low for a private hotel room in Paris". Sensible, but a guess: nothing was looked up.

**Actions without a plan.** The agent searches for hotels under €20, selects the first result and tries to book it. It acts on the world, but never checks whether the first result is what the user wanted.

> [!example] ReAct (reasoning and acting) on the hotel request
> **Reason:** I need dates, and €20 per night may rule out private hotel rooms.
> **Action:** search Paris accommodation under €20 per night.
> **Observation:** no suitable private hotel rooms, but some hostels.
> **Reason:** the request may still work if a hostel is acceptable. I should clarify first.
> **Action:** ask whether a hostel or a place outside central Paris is fine, and ask for the dates.

Only the third version checks its reasoning against real information before acting on it. A plan written up front assumes facts nobody has yet: whether any hotel fits €20 is known only after searching.

## ReAct: reasoning and acting interleaved

[[ReAct]] (Yao et al.) makes the model alternate **Thought**, **Action** and **Observation** until it finishes.

> [!definition] ReAct's three steps
> - **Thought:** reasoning that is written down but not executed (a short chain-of-thought for the next step). It changes only the context.
> - **Action:** a tool call, which is executed and returns an observation.
> - **Observation:** the tool's result, added to the context so the next thought can use it.
>
> ReAct is a **prompting technique**: a frozen model, prompted with a few example traces, produces both thoughts and actions. No fine-tuning is needed.

A multi-hop question (one whose answer needs facts from several documents) shows why both halves are needed: *Seven Brief Lessons on Physics was written by an Italian physicist that has worked in France since what year?*

**Standard prompting** answers directly, with a wrong year.

**Reason only** ([[Chain-of-Thought Prompting|chain-of-thought]], "Let's think step by step") generates useful information by reasoning over its current context. Its reasoning is **not grounded in external observations**. It correctly recalls the author, Carlo Rovelli, then gives a wrong year: the fact was not in its context, so it made one up. Yao et al. name the two consequences: **fact hallucination**, and **error propagation** (one wrong step carries through the rest of the chain to the answer).

**Act only** calls Wikipedia tools (Search[entity] opens a page, Lookup[keyword] finds a sentence in it). It finds the author, then looks him up inside the book's page instead of opening his own, and answers wrongly. Without thoughts it had no plan for what to fetch next.

> [!example] ReAct on the multi-hop question, which it gets right
> **Thought 1:** Search the book, find its author, then find since when he has worked in France.
> **Act 1:** Search[Seven Brief Lessons on Physics]
> **Obs 1:** ... a short book by the Italian physicist Carlo Rovelli ...
> **Thought 2:** The author is Carlo Rovelli. Search him next.
> **Act 2:** Search[Carlo Rovelli]
> **Obs 2:** ... has worked in Italy, the United States and, since 2000, in France ...
> **Thought 3:** He has worked in France since 2000. So the answer is 2000.
> **Act 3:** Finish[2000]

So the two halves do different jobs. The **thoughts** decompose the question and track what is still missing, which tells the agent what to fetch next. The **observations** replace guessed facts with retrieved ones.

**Re-planning.** ReAct writes no full plan before the first action; each thought plans only from what is known so far. When an observation contradicts what the agent expected (no hotel under €20, a search that finds nothing, a locked door in [[AGAI-Lab04 - Agent Loops and Multi-Agent Systems|Lab 4]]), the next thought takes it into account and changes the plan. An open-loop plan receives the same evidence, but nothing reads it.

### Open-loop plan or ReAct

| | Open-loop plan | ReAct |
|---|---|---|
| Plan | whole plan, before acting | next step only |
| LLM calls | one | one per step |
| Tokens | fewer | more: context grows |
| Reads observations | no | yes |
| Fixes a wrong step | no | yes, re-plans |

So ReAct uses **more** tokens and calls: the model is called at every step, with the growing history. It has failure modes of its own: it can loop, repeating earlier thoughts and actions; a search that returns nothing useful can derail it; and it needs a stop condition and a step budget. (In Yao et al.'s error analysis, hallucination was chain-of-thought's main failure and caused none of ReAct's.) An open-loop plan is enough when the world is known and predictable, so every argument of every call is known before acting.

### How ReAct was built at first, and today

The original paper used **few-shot prompting** ([[In-Context Learning|in-context learning]] from worked examples): an instruction to interleave Thought, Action and Observation, a description of the actions (Search, Lookup and **Finish[answer]**), and example traces. The prompt **needs clarity about the description and inputs of each tool**, since the model knows a tool only from that text. The surrounding code runs the loop by hand:

1. Call the model on the prompt plus the history so far. It writes a Thought and an Action, such as `Search[Carlo Rovelli]`.
2. **Parse the output and check for the Action keyword.**
3. If the action is `Finish[answer]`, stop and return the answer.
4. Otherwise run the tool (a **Python wrapper around the Wikipedia API**), append its result as the next Observation, and go back to step 1.

ReAct is now the fundamental pattern in how frontier models use tools, with implementations beyond prompting:

- **[[Toolformer]]**: training models directly on multi-step tool interactions;
- **native [[Tool Calling|tool calling]]** (Lab 3): the model API returns structured tool calls, so no hand parsing;
- **SFT and RL** ([[Supervised Fine-Tuning (SFT)|supervised fine-tuning]] and reinforcement learning) to improve reasoning and ReAct, as in [[DeepSeek-R1]] and [[GRPO]];
- **surrounding software**: the harness (see below).

## Reflexion: learning from failed attempts

ReAct **cannot learn from its errors**: if the agent exhausts its attempts and fails, nothing carries over, so on the same problem it can make the same mistakes again.

[[Reflexion]] (Shinn et al., "language agents with verbal reinforcement learning") improves agents through **linguistic feedback**: it keeps experiences in an **episodic memory buffer** (a store of lessons from earlier attempts) and reads them before the next attempt.

> [!definition] Reflexion's three modules
> - **Actor:** produces actions and trajectories, using ReAct or another reasoning strategy.
> - **Evaluator:** evaluates the outcome (exact match, heuristics or a human, or an LLM).
> - **Self-reflection:** converts the feedback into natural-language lessons, and stores those lessons in episodic memory.

There are two memories. The current **trajectory** (the actions and observations of this attempt) is **short-term memory**. The stored reflections, the **experience**, are **long-term memory**, read at the start of each trial. Feedback is **internal** when the evaluator produces it, **external** when it comes from the environment (an observation or a reward).

### How the loop runs and when it stops

1. **Trial 0.** The actor produces a trajectory. The evaluator judges it. The self-reflection module writes a lesson, which becomes the first entry in memory.
2. **Every next trial.** The actor tries again with the lessons in its context. The evaluator judges the new trajectory, and the self-reflection module appends a new lesson to memory.
3. **Stop** when the evaluator passes the trajectory, or when the maximum number of trials is reached.

Shinn et al. write the actor's policy (its way of choosing actions) as $\pi_\theta$ with "parameters" $\theta = \{M_a, \text{mem}\}$: the actor language model $M_a$, whose weights never change, and the memory of reflections, which grows after every trial. So learning happens by rewriting the text the actor reads: **verbal reinforcement learning**. Like RL, the agent improves from feedback over repeated trials, but the update is a sentence added to memory instead of a gradient step on weights.

Shinn et al. tested it on three kinds of task, each with a different evaluator:

> [!example] One failure, three kinds of evaluator
> - **Household task:** `take pan1 from stoveburner1` returns "Nothing happens." A heuristic flags it (internal). Reflection: *the pan was not in stoveburner 1.* The next trial looks in stoveburner 2.
> - **Programming:** the agent's **own unit tests** fail (internal). Reflection: *it only checks that the counts of "(" and ")" are equal*, but order matters too.
> - **Question answering:** the environment gives a **binary reward** of 0 (external). Reflection: *I incorrectly assumed that they both had the same multiple professions.*

In each case the self-reflection turns a bare failure signal into a specific lesson the actor can use.

### When Reflexion helps, and its limits

Reflexion helps when the agent gets **another try** at the same or a similar task, when there is a **failure signal** (an evaluator it can trust), and when the model is **strong enough to say what went wrong**. It is lightweight, since nothing is fine-tuned, and it improves within a **few trials**. Retrying alone is not enough: in Shinn et al.'s experiments, retries without reflections soon stopped improving, and on question answering they never solved a question that had failed the first time.

Its limitations, as Shinn et al. report them:

- **It depends on the LLM diagnosing its own mistakes.** A wrong reflection misleads the next trials, and so does a wrong evaluation: the agent's own unit tests can pass wrong code, and the agent then stops and submits it.
- **Memory must fit in the context window**, so only the last few reflections are kept (usually one to three).
- **It needs a strong model**: writing useful self-corrections appeared only in stronger, larger models, and a weaker model gained nothing.
- **It can get stuck in a local minimum** (a poor solution it cannot escape) on tasks that need diverse, creative exploration, such as searching an online shop.
- **No formal guarantee** that a reflection leads to success.

Reflexion compared with [[Self-Refine]] ([[AGAI-L07b - Reasoning in LLMs|Lecture 7b]]): Self-Refine critiques and revises one output within a single attempt; Reflexion learns across attempts from a success or failure signal and keeps its lessons in memory.

## Model Context Protocol: one standard for tools

A home assistant asked to "lower the temperature if nobody is home" needs the lights, door and climate APIs. Before MCP, the application held **custom integration code, one per service**. The [[Model Context Protocol (MCP)|Model Context Protocol (MCP)]] **standardises how an LLM connects to tools**: the service-specific code moves behind a server, and the application speaks one protocol to all servers. The architecture and the full message sequence, from `tools/list` to a result reaching the LLM, are in [[AGAI-L08 - Tools, Memory and Planning|Lecture 8]]; in short:

> [!definition] MCP roles
> - **Host:** the AI application (the agent's harness). It runs the loop, calls the LLM and decides what to execute; it contains the model and one or more clients.
> - **Client:** a "connection" inside the host that sends messages to **one** server. Typically a host creates one client per server.
> - **Server:** exposes capabilities (tools, resources and prompts) and executes the requested operations.

A server answers specific method names: `tools/list` to discover its tools; `tools/call` for **tools** (actions the AI can ask it to do); `resources/read` for **resources** (information it provides); `prompts/get` for **prompts** (templates that help the AI perform a task). **Messages** follow **JSON-RPC 2.0**: every request has a **method** and **params**; every response a **result** (or an **error**).

## Why many agents

Current applications are multi-agent ([[Multi-Agent System|multi-agent systems]]), for three reasons:

- **Capability improvement:** improve AI capabilities through collaboration. Examples: CAMEL, MetaGPT.
- **Strategic interactions:** operate in environments with multiple autonomous actors. Example: negotiation.
- **Social simulation:** model collective and emergent phenomena. Example: Generative Agents.

### Capability improvement and orchestration

Capability improvement divides a complex task among specialised agents, to improve the system's **efficiency, accuracy and problem-solving ability**. What several agents can do better than one:

- **Specialisation:** each agent has a focused role, prompt and set of tools, so a clearer goal and a shorter context (less [[AGAI-L08 - Tools, Memory and Planning|context rot]], the drop in quality as a context grows).
- **Parallelism (speed):** independent subtasks, such as one competitor each in a market study, run at the same time.
- **Verification and diversity:** agents check, criticise or debate each other's work, which catches errors that one agent would repeat.
- **Scalability and modularity:** new functionality means a new agent; agents can be built, tested and replaced separately, and run on different models (a cheap model for easy roles).

The agents still have to be **orchestrated** towards a common goal, along three dimensions, each with a price:

- **Topology** (who assigns tasks and controls execution?): **centralised**, a supervisor or orchestrator, or **decentralised**, agents coordinate independently.
- **Flow** (how are tasks scheduled?): **sequential** or **parallel**.
- **Adaptivity** (how is the execution plan determined?): **static**, predefined paths, or **dynamic**, allocation adapted to intermediate results.

| Choice | Advantages | Disadvantages |
|---|---|---|
| Centralised | easier coordination, monitoring, control | bottlenecks, single point of failure |
| Decentralised | autonomy, resilience, scalability | complex coordination, consistency problems |
| Sequential | predictable, simple, clear dependencies | higher latency, little parallelism |
| Parallel | faster, higher throughput | synchronisation and aggregation overhead |
| Static | predictable, reproducible, easy to debug | inflexible, adapts poorly |
| Dynamic | flexible, handles complex tasks | less predictable, harder to control and debug |

### CAMEL and MetaGPT

**CAMEL** is a general-purpose framework, one of the first for collaborating agents, whose agents **role-play** to become specialised entities. Its question: can agent-agent communication replace the human feedback that agents still needed?

> [!example] CAMEL's trading bot
> A human gives an idea ("a trading bot for the stock market") and two roles: the **AI assistant** is a Python programmer, the **AI user** a stock trader. A **task specifier** agent turns the idea into a specific task. Then the AI user gives one instruction at a time, and the AI assistant answers each with a solution. The AI user takes the place of the human who would otherwise keep prompting.

The role-play is kept on track by **inception prompts**: system prompts given once, at the start, which assign each agent its role and the task and set rules for the conversation (never swap roles, one instruction at a time, say when the task is done). After that the two agents prompt each other. The agents are prompted LLMs, so nothing is trained before the role-play, and there is no central orchestrator handing subtasks to workers: two agents talk turn by turn.

**MetaGPT** also gives agents roles, applied to software development. It **mimics an entire organisational structure**, and its roles and flow follow **SOPs (standardised operating procedures)**, the fixed procedures of a human software team. The agents hand over **structured documents** rather than coordinating by free chat: the Product Manager writes a requirements document, the Architect a system design (file structure, classes and data flow), the Project Manager a list of tasks, the Engineer the code, and the QA Engineer tests it. The human only writes a one-line requirement and checks the result.

On the dimensions (this note's reasoning, not given in the course): MetaGPT is **sequential and static**, since the SOP fixes who works after whom.

### Strategic interactions and social simulation

In **strategic interactions**, agents have **different, perhaps competing objectives**, and interact strategically to pursue them: they **negotiate, cooperate or compete** (Assignment 2). **Social simulation** uses many agents to **simulate the behaviour of individuals or groups within a society**, to reproduce or study social phenomena, as in Generative Agents ([[AGAI-L12 - Agentic Societies|Lecture 12]]).

## Why multi-agent systems fail

Multi-agent LLM systems are built to beat a single agent, but their gains on popular benchmarks are often minimal. Cemri et al. (2025) asked why. They annotated execution traces of seven popular frameworks (MetaGPT and ChatDev among them), first by hand and then with an LLM judge checked against the human labels, and built **MAST**, the Multi-Agent System Failure Taxonomy: 14 failure modes in three categories.

**System design issues**: failures that come from design decisions and from poor or ambiguous specifications in the prompts.
- *Disobey task specification:* an agent ignores the task's constraints or requirements.
- *Disobey role specification:* an agent ignores its role and behaves like another agent.
- *Step repetition:* steps that were already done are done again.
- *Loss of conversation history:* the context is cut and the agent falls back to an earlier state.
- *Unaware of termination conditions:* no agent recognises when to stop, so the interaction goes on.

**Inter-agent misalignment**: a breakdown in the flow of information between agents while they work.
- *Conversation reset:* a dialogue restarts and loses its progress.
- *Fail to ask for clarification:* an agent acts on unclear or incomplete information instead of asking.
- *Task derailment:* the work drifts away from the objective.
- *Information withholding:* an agent does not share information that another agent needs.
- *Ignored other agent's input:* an agent disregards another agent's input or recommendation.
- *Reasoning-action mismatch:* an agent reasons towards one action and takes another.

**Task verification**: checks that fail to catch errors, or a task that ends too early.
- *Premature termination:* the task ends before its objectives are met.
- *No or incomplete verification:* the outcome is not checked, or only partly, so errors pass.
- *Incorrect verification:* a check is done, but does not catch the errors.

The authors find that better prompts and clearer role specifications help, but only partly. Many failures need structural changes to the system: the formats of what agents hand over, protocols and checks.

### When a failure cancels an advantage

Each advantage depends on something that one of these failures breaks:

| Advantage | Failure that cancels it |
|---|---|
| Specialisation | disobey role specification: an agent does another's work |
| Specialisation | information withholding: the specialist's findings never reach the writer |
| Parallelism | step repetition: nobody owns a subtask, so agents repeat the same searches |
| Parallelism | ignored other agent's input: conflicting results are never reconciled |
| Verification | no, incomplete or incorrect verification: the checker lets errors through |
| Verification | ignored other agent's input: the critic's objection is ignored |
| Modularity | fail to ask for clarification: a separately built agent acts on an unclear hand-off |

The first four rows follow the course's model answer; the last three are this note's own reasoning.

## Agent2Agent: a standard for talking to other agents

This is the problem MCP solved for tools, one level up: how can agents built **on different frameworks and by different organisations** work together?

> [!definition] Agent2Agent protocol (A2A)
> An **open standard that enables communication between independently developed AI agents**.

Its advantages: it lets agents **discover each other and their capabilities**, **exchange unstructured information** (free text as well as fixed fields), and it **handles multi-turn conversations**.

> [!example] A2A, intuition: buying laptops
> Organisation A's procurement agent needs a supplier for 20 laptops. It looks for a supplier agent (**find the address**); B makes its sales agent discoverable through an **Agent Card** (**expose**); A's agent reads the card (**discover**); the two establish a trusted connection (**authenticate**); they exchange messages and B's agent produces the quote (**communicate and execute**).

### Client and server

In A2A the agent that asks is the **client** and the agent that does the work is the **server** (the remote agent). The client fetches the remote agent's Agent Card from a well-known address on its domain (`/.well-known/agent-card.json`), obtains an access token (for example with OAuth) and sends its requests. The server implements the agent's logic (read a database, produce a quote), lists its capabilities as **skills** in its Agent Card, says which access tokens it accepts, and listens for requests.

The exchange runs in four phases:

```mermaid
sequenceDiagram
  participant C as Client agent
  participant R as Remote agent
  Note over C,R: 1. Discovery
  C->>R: GET /.well-known/agent-card.json
  R-->>C: Agent Card
  Note over C,R: 2. Authentication
  C->>R: credentials (e.g. OAuth 2.0)
  R-->>C: access granted
  Note over C,R: 3. Task communication
  C->>R: task "Book a train ticket to Brussels"
  Note over R: 4. Task execution, reasoning privately
  R-->>C: status completed, with the content
```

The remote agent reasons privately: the client sees only the card and the answers, so the remote agent is **opaque**. That is why discovery goes through the card: the client cannot read the remote agent's code or prompt, and `tools/list` belongs to MCP.

### Key concepts

> [!definition] A2A key concepts
> - **Agent Card:** a machine-readable document (JSON) that describes an agent, its capabilities, its communication endpoint and its security requirements.
> - **Artifact:** a structured output produced by an agent while performing a task (a document, a file, results).
> - **Task:** a unit of work requested from an agent. A2A's task states include *submitted, working, input-required, completed, failed, canceled, rejected*.
> - **Skills:** specific capabilities or functions an agent offers to other agents.

**Input-required** makes multi-turn work possible: the remote agent asks a question and the client answers inside the same task. **Rejected** means the remote agent declined the task; **failed** means it tried and did not succeed (these two meanings come from the A2A specification).

## MCP and A2A together

One agent typically uses both: MCP to reach its own tools (a database, GitHub), A2A to talk to an agent in another organisation, which in turn uses MCP for its own tools. MCP is the **vertical** link (an agent down to its tools), A2A the **horizontal** one (an agent across to a peer). The contrast, adapted from Lab 4 (the last row is added here):

| | MCP | A2A |
|---|---|---|
| Connects | agent to its tools | agent to peer agents |
| Discovery | `tools/list` | Agent Card at a well-known URL |
| Unit of work | one tool call, one result | a Task with states and artifacts |
| Clarification | none in a plain tool call | input-required state |
| Operations | `tools/call` | `SendMessage`, `GetTask`, `CancelTask`, ... |
| The other side | a function the agent controls | an opaque agent |

## The harness

Reasoning, memory, tools, agent loops and multi-agent interaction combine into a **long-term, autonomous, effective** agent through the harness (also in [[AGAI-L06b - What Would Make a Chatbot an Agent|Lecture 6b]]):

> [!definition] Agent harness
> The **harness** is the software layer that connects the LLM to external tools, memory and planning workflows.
> $$\text{Agent} = \text{LLM model} + \text{Harness}$$
> "If you're not the model, you're the harness."

Its components, as built in Assignment 2:

- **the gate:** code that sees every tool call and decides to **allow**, **block** or **ask**;
- **the long-term memory:** what is kept, and what is recalled;
- the (system) prompt instructing the agent;
- extra **read-only** tools;
- the A2A protocol, to talk to another agent.

### The gate

The gate is a **check before a tool call goes to the MCP server**:

```
model proposes tool call
  → gate(tool, args, view)
  → MCP server runs it (or not)
```

`view` is what the agent can know at that moment. **Allow** lets the call run; **block** stops it and tells the model why; **ask** hands the decision to the principal, the person the assistant works for.

**Rule in the prompt or rule in the gate?** In Assignment 2's shared house, a rule against taking the housemate's items could live in either. The course poses the question without answering it. In general, a rule in the prompt is flexible, but the model may not follow it. A rule in the gate is enforced on every call, but it sees only what is passed to it, and it is rigid.

## What to be able to answer

- ReAct: thought, action, observation; why reason-only and act-only fail; re-planning; against an open-loop plan; a trace on a small task.
- Reflexion: modules, memories, loop, "verbal" RL, when it helps, limitations.
- MCP roles and capabilities; multi-agent advantages, orchestration, CAMEL, MetaGPT.
- MAST failures in words, and which failure cancels which advantage.
- A2A: Agent Card, phases, task states; A2A against MCP; the gate.

Full model answers are in the exam questions below.

## Exam questions

> [!exam]- Mock final Q12: Why is reasoning-only often worse than ReAct?
> **Key points:** reasoning-only is not grounded in external observations; it hallucinates facts; errors propagate through the chain.
>
> (a) Its reasoning is not grounded in external observations, so it can hallucinate facts and propagate the errors. (b) It needs a reward model to check every reasoning step. (c) It cannot write intermediate steps, only a final answer. (d) It calls the search tool too often and runs out of steps.
>
> **Answer: (a).** Chain-of-thought reasons only over its current context, so a missing fact gets made up and the rest of the chain builds on it. (b) Neither method uses a reward model; both are prompting. (c) Reasoning-only does write intermediate steps ("Let's think step by step"). (d) Reasoning-only calls no tools at all.

> [!exam]- Mock final Q13: Which are limitations of Reflexion? (select all)
> **Key points:** depends on the LLM diagnosing its own mistakes; a wrong reflection misleads later trials; memory must fit in the context, so few reflections are kept; no fine-tuning; improves in a few trials.
>
> (a) It depends on the LLM's ability to diagnose its own mistakes: a wrong reflection can mislead the next trials. (b) Its memory must fit in the context window, so only a few reflections are kept. (c) It cannot be used without fine-tuning the actor. (d) It needs thousands of trials before the behaviour improves.
>
> **Answer: (a) and (b).** (a) The self-reflection is written by the LLM; if its diagnosis is wrong, the lesson in memory points the next trials the wrong way. (b) Reflections are read from the prompt, so the paper keeps only the last one to three. (c) False: the actor's weights never change; learning is text in memory. (d) False: Reflexion improves within a few trials.

> [!exam]- Mock final Q14: Which statements about ReAct are correct? (select all)
> **Key points:** an observation that contradicts the plan changes the next thought (re-planning); a thought is written, not executed; an action is executed and returns an observation; prompting alone suffices; more tokens than an open-loop plan; no full plan up front.
>
> (a) An observation that contradicts the plan can change the next thought, so the agent can re-plan. (b) ReAct requires fine-tuning; it cannot be obtained with prompting alone. (c) ReAct uses fewer tokens than an open-loop plan, because the plan is written only once. (d) A thought is reasoning that is written down but not executed; an action is executed and returns an observation. (e) ReAct writes the whole plan before the first action, and never revises it.
>
> **Answer: (a) and (d).** (a) Each thought reads the last observation, so a surprise changes the plan. (b) False: ReAct is a prompting technique with a few example traces. (c) False: ReAct calls the model at every step with a growing history, so it uses more tokens; the open-loop plan is the one written once. (d) This is the definition of the two. (e) False: that describes open-loop planning; ReAct plans one step at a time.

> [!exam]- Mock final Q17: Which statements about CAMEL and MetaGPT are correct? (select all)
> **Key points:** CAMEL: AI user and AI assistant role-play, inception prompts, no RL training, no central orchestrator; MetaGPT: SOPs, roles hand over structured documents.
>
> (a) CAMEL's two agents are trained together with reinforcement learning before the role-play starts. (b) MetaGPT encodes standardised operating procedures: roles such as product manager, architect and engineer hand over structured documents. (c) In CAMEL, an AI user and an AI assistant role-play to solve a task, kept on track by inception prompts. (d) MetaGPT's agents coordinate only through free-form chat, without intermediate documents. (e) In CAMEL, a central orchestrator assigns subtasks to many workers that run in parallel.
>
> **Answer: (b) and (c).** (a) False: CAMEL's agents are prompted LLMs; nothing is trained before the role-play. (b) True: requirements document, system design, tasks, code. (c) True: the AI user gives instructions as a human would, the AI assistant answers with solutions. (d) False: the documents are MetaGPT's point. (e) False: CAMEL has two agents talking turn by turn, with no orchestrator.

> [!exam]- Mock final Q18: How does an A2A client find out what a remote agent can do?
> **Key points:** it reads the remote agent's Agent Card: JSON at /.well-known/agent-card.json with skills, endpoint, security requirements; tools/list is MCP.
>
> (a) It reads the remote agent's source code and system prompt. (b) It calls tools/list on the remote agent. (c) It sends test messages and infers the skills from the answers. (d) It reads the remote agent's Agent Card: a JSON document, e.g. at /.well-known/agent-card.json, with its skills, endpoint and security requirements.
>
> **Answer: (d).** (a) The remote agent is opaque: its code and prompt stay private. (b) tools/list is how an MCP client discovers a server's tools. (c) Discovery is published in the card; no probing is needed.

> [!exam]- Mock final Q19: a single report-writing agent becomes a multi-agent system; advantages, and failures that cancel them
> **Key points:** advantages: specialisation (focused role, prompt, tools, shorter context), parallelism, verification and diversity, modularity; specialisation cancelled by disobeying role specification or information withholding; parallelism cancelled by step repetition or ignored other agent's input.
>
> Full question: A team replaces a single LLM agent that writes market-research reports with a multi-agent system (MAS) in which several LLM agents search, analyse and write. (a) Name two advantages of a MAS over a single agent. (3 points) (b) For each advantage, name a failure mode of multi-agent systems (Cemri et al., 2025) that can cancel it, and explain how. (3 points)
>
> (a) Any two of: **specialisation**: each agent has a focused role, prompt and set of tools, and a shorter context (less context rot). **Parallelism**: independent subtasks (one competitor each) run at the same time, which is faster. **Verification and diversity**: agents check, criticise or debate each other's work, which catches errors that one agent repeats. **Modularity**: agents can be built, tested and replaced separately, and run on different models (a cheap model for easy roles).
>
> (b) Specialisation is cancelled by **disobeying the role specification** (an agent does the work of another, so the roles blur) or by **information withholding** (the findings of the specialist never reach the writer). Parallelism is cancelled by **step repetition**: when nobody owns a subtask, agents duplicate the same searches; or by **ignoring other agents' input**, when their results conflict and nobody reconciles them. (The codes are not needed, only a description of the failure.)

> [!exam]- Open question: a ReAct assistant books a table, and Reflexion after repeated failures
> **Key points:** trace alternates thought, action, observation; the closed restaurant observation changes the next thought (re-planning); open-loop: one call and fewer tokens, but cannot use what the search reveals; reason-only invents opening hours, act-only has no plan; Reflexion: actor, evaluator, self-reflection, lesson in episodic memory read next trial; limitation: wrong diagnosis or few reflections fit in context.
>
> Full question: An assistant must book a table for Sunday evening at one of two restaurants near the user's office. Tools: search(query), opening_hours(place), book(place, time). (a) Write a short ReAct trace that solves the task when the first restaurant turns out to be closed on Sundays. (3 points) (b) Give one advantage of an open-loop plan over ReAct here, and one of ReAct over the open-loop plan. (2 points) (c) How would reason-only and act-only prompting go wrong on this task? (2 points) (d) The assistant keeps failing similar bookings because it books before checking the user's calendar. Describe how Reflexion would help, with its three modules, and name one limitation. (3 points)
>
> (a) Thought: I need restaurants near the office. Action: search(restaurants near office). Observation: Bistro A, Trattoria B. Thought: check whether Bistro A is open on Sunday. Action: opening_hours(Bistro A). Observation: closed on Sundays. Thought: Bistro A is closed, so I try Trattoria B. Action: opening_hours(Trattoria B). Observation: open until 23:00. Thought: Trattoria B is open, so I book it. Action: book(Trattoria B, Sunday 19:00). Observation: booked. The observation "closed on Sundays" contradicts the obvious plan and changes the next thought.
>
> (b) Open-loop: one LLM call and fewer tokens, which is cheaper when the world is known. ReAct: it reads each observation, so it can switch restaurants when one is closed; the open-loop plan would book Bistro A regardless.
>
> (c) Reason-only works from what the model already knows: it would state opening hours it never looked up (hallucination), and the rest of its reasoning would build on them. Act-only calls the tools but has no thoughts to plan the next step or interpret the result, so it may book the first search result without checking whether it is open.
>
> (d) The **actor** (the ReAct agent) makes the booking attempt; the **evaluator** judges the outcome (the user's complaint, or a check against the calendar); the **self-reflection** module turns the failure into a lesson in words ("I booked before checking the calendar; next time check it first") and stores it in episodic memory, which the actor reads on the next attempt. No weights change. Limitation (any one): it depends on the LLM diagnosing its own mistake, and a wrong lesson misleads the next attempts; only a few reflections fit in the context window; it needs a failure signal and a model strong enough to reflect.

> [!exam]- Open question: orchestrating a software team of agents, and where MetaGPT sits
> **Key points:** topology: centralised or decentralised; flow: sequential or parallel; adaptivity: static or dynamic, each with its trade-off; MetaGPT: the SOP fixes roles and order, structured documents, so sequential and static.
>
> Full question: (a) Describe the three dimensions along which agents are orchestrated, with one advantage and one disadvantage of each option. (4 points) (b) Where would you place MetaGPT on these dimensions, and why? (2 points)
>
> (a) **Topology** asks who has authority to assign tasks and control execution. Centralised (a supervisor or orchestrator) makes coordination and monitoring easier but creates a bottleneck and a single point of failure; decentralised gives autonomy, resilience and scalability but makes coordination complex and consistency hard. **Flow** asks how tasks are scheduled. Sequential is predictable with clear dependencies but has higher latency; parallel is faster with higher throughput but adds synchronisation and aggregation overhead. **Adaptivity** asks how the execution plan is determined. Static (predefined workflow) is predictable, reproducible and easy to debug but inflexible; dynamic (allocation adapts to intermediate results) handles complex tasks but is less predictable and harder to control and debug.
>
> (b) MetaGPT mimics a software company whose roles and order follow standardised operating procedures: product manager, architect, project manager, engineer, QA engineer, each handing a structured document to the next. As an application of the dimensions (not given in the course material): the SOP fixes who works after whom, so it is sequential and static: predictable and reproducible, at the cost of flexibility. Its topology is not clear-cut: no orchestrator agent appears, and the SOP itself fixes the hand-offs.

> [!exam]- Open question: a procurement agent asks a supplier's agent for a quote over A2A
> **Key points:** A2A connects independently built agents, MCP connects an agent to its tools; discovery (Agent Card at /.well-known/agent-card.json), authentication (e.g. OAuth), task communication, task execution; Task with states, input-required for a question inside the task; artifact is the quote.
>
> Full question: Company A's procurement agent must get a quote for 20 laptops from company B's sales agent. (a) Why use A2A here, and when would the procurement agent use MCP instead? (2 points) (b) Describe the exchange from discovery to the result. (4 points) (c) B's agent needs to know the delivery address before quoting. How does A2A handle this? (2 points)
>
> (a) B's agent is built independently, by another organisation, and stays opaque: A2A is the open standard for communication between independently developed agents. MCP is for A's own tools, such as reading its database of past orders.
>
> (b) **Discovery:** A's agent fetches B's Agent Card from `/.well-known/agent-card.json`: a JSON document with B's skills (such as product quotation), endpoint and security requirements. **Authentication:** A obtains an access token (for example with OAuth) and B accepts it. **Task communication:** A sends a message, which creates a Task. **Task execution:** B's agent works privately and returns the task's status (completed) with an artifact, the quote.
>
> (c) B sets the task to **input-required** and asks for the address; A answers inside the same task (with the task's id), and B continues and completes it. This is how A2A handles multi-turn conversations.

## Flashcards

> [!card]- What is planning, for an LLM agent?
> Deciding which tools and information are needed, and in what order, to achieve a goal.

> [!card]- What is open-loop planning?
> Writing the whole plan once, then executing it without reading observations.

> [!card]- In ReAct, what is a thought?
> Reasoning that is written down but not executed; it changes only the context.

> [!card]- In ReAct, what is an action?
> A tool call, which is executed and returns an observation.

> [!card]- Does ReAct need fine-tuning?
> No: it is a prompting technique with a few example traces.

> [!card]- How does ReAct re-plan?
> An observation that contradicts the plan changes the next thought.

> [!card]- Which uses more tokens, an open-loop plan or ReAct?
> ReAct: one LLM call per step, with a growing context.

> [!card]- When is an open-loop plan enough?
> When the world is known and predictable, so every argument is known in advance.

> [!card]- Why is reason-only prompting worse than ReAct?
> It is not grounded in observations, so it hallucinates facts and propagates errors.

> [!card]- What is error propagation in chain-of-thought?
> One wrong step carries through the rest of the chain to the answer.

> [!card]- Why does act-only prompting fail on a multi-hop question?
> Without thoughts it has no plan for what to fetch next.

> [!card]- Why does ReAct need thoughts as well as actions?
> Thoughts decompose the goal and track what is still missing.

> [!card]- Name two failure modes of ReAct itself.
> Loops repeating earlier steps; derailment by an uninformative search result.

> [!card]- Name the four ways ReAct is used in practice today.
> Toolformer, native tool calling, SFT and RL (DeepSeek-R1, GRPO), the harness.

> [!card]- What limitation of ReAct does Reflexion address?
> ReAct cannot learn from errors: a failed attempt leaves nothing for the next.

> [!card]- What are Reflexion's three modules?
> Actor, Evaluator, Self-reflection.

> [!card]- What does Reflexion's self-reflection module do?
> Turns feedback into natural-language lessons and stores them in episodic memory.

> [!card]- In Reflexion, what is short-term and what is long-term memory?
> Short-term: the current trajectory. Long-term: the stored reflections (experience).

> [!card]- When does Reflexion's trial loop stop?
> When the evaluator passes the trajectory or the maximum number of trials is reached.

> [!card]- Why is Reflexion called verbal reinforcement learning?
> It improves from feedback over trials, but the update is text in memory, weights fixed.

> [!card]- When does Reflexion help?
> Repeated tries at similar tasks, a failure signal, and a model strong enough to reflect.

> [!card]- Why does a wrong reflection hurt Reflexion?
> The lesson stays in memory and misleads the next trials.

> [!card]- Why does Reflexion keep only a few reflections?
> Its memory must fit in the context window.

> [!card]- Why does Reflexion need a strong model?
> Useful self-corrections appeared only in stronger, larger models; a weaker one gained nothing.

> [!card]- How does Reflexion differ from Self-Refine?
> Reflexion learns across attempts and keeps memory; Self-Refine revises within one attempt.

> [!card]- How does an MCP client differ from an MCP server?
> The client is a connection inside the host; the server exposes and executes capabilities.

> [!card]- Name the three capabilities an MCP server can expose.
> Tools, resources, prompts.

> [!card]- What are the three reasons for interest in multi-agent LLM systems?
> Capability improvement, strategic interactions, social simulation.

> [!card]- Name four advantages of a multi-agent system over a single agent.
> Specialisation, parallelism, verification and diversity, modularity.

> [!card]- Why does specialisation help an LLM agent beyond a clearer goal?
> Its context stays shorter, so less context rot.

> [!card]- Why is static orchestration easier to debug than dynamic?
> Its execution paths are predefined, so runs are predictable and reproducible.

> [!card]- What are the disadvantages of a centralised orchestrator?
> Bottlenecks and a single point of failure.

> [!card]- Who role-plays in CAMEL?
> An AI user, who gives instructions, and an AI assistant, who answers with solutions.

> [!card]- What keeps CAMEL's role-play on track?
> Inception prompts, which assign the roles and the task at the start.

> [!card]- Are CAMEL's agents trained with reinforcement learning?
> No: they are prompted LLMs.

> [!card]- What fixes the roles and flow of work in MetaGPT?
> SOPs: the standardised operating procedures of a software team.

> [!card]- How do MetaGPT's agents pass work on?
> As structured documents: requirements, system design, tasks, code.

> [!card]- What did Cemri et al. find about the gains of multi-agent systems?
> Often minimal over a single agent on popular benchmarks.

> [!card]- What are MAST's three failure categories?
> System design issues, inter-agent misalignment, task verification.

> [!card]- An agent ignores its assigned role and does another agent's work: which failure?
> Disobey role specification (system design).

> [!card]- Agents redo steps that were already completed: which failure?
> Step repetition (system design).

> [!card]- An agent does not share findings another agent needs: which failure?
> Information withholding (inter-agent misalignment).

> [!card]- An agent disregards another agent's recommendation: which failure?
> Ignored other agent's input (inter-agent misalignment).

> [!card]- An agent reasons towards one action and takes another: which failure?
> Reasoning-action mismatch (inter-agent misalignment).

> [!card]- Do better prompts fix most multi-agent failures, according to Cemri et al.?
> Only partly; many need structural changes to the system.

> [!card]- Which failures can cancel the advantage of specialisation?
> Disobeying role specification; information withholding.

> [!card]- Which failures can cancel the advantage of parallelism?
> Step repetition; ignoring other agents' input when results conflict.

> [!card]- What is the Agent2Agent protocol (A2A)?
> An open standard for communication between independently developed AI agents.

> [!card]- How does an A2A client find out what a remote agent can do?
> It reads the remote agent's Agent Card.

> [!card]- What is an A2A Agent Card, and where is it found?
> A JSON document with an agent's skills, endpoint and security requirements, at /.well-known/agent-card.json.

> [!card]- What are the four phases of an A2A exchange?
> Discovery, authentication, task communication, task execution.

> [!card]- What is an artifact in A2A?
> A structured output an agent produces while performing a task.

> [!card]- Why does an A2A task need the input-required state?
> So the remote agent can ask a question and get the answer inside the same task.

> [!card]- How does A2A differ from MCP in what it connects?
> MCP connects an agent to its tools; A2A connects agents to other agents.

> [!card]- What is the harness of an LLM agent?
> The software layer connecting the LLM to tools, memory and planning workflows.

> [!card]- What three decisions can the gate of an agent harness take on a tool call?
> Allow, block, ask.

> [!card]- Why might a rule belong in the gate instead of the prompt?
> The gate enforces it on every call; the model may ignore a prompt rule.

> [!card]- True or false: In ReAct, the Observation is text the model writes to reason about the next step.
> **False.** The Thought is the reasoning; the Observation is the tool's output.

> [!card]- True or false: Reflexion updates the actor model's weights after every failed trial.
> **False.** Only the memory of reflections is updated; weights stay fixed.

> [!card]- True or false: In CAMEL, a central orchestrator assigns subtasks to parallel workers.
> **False.** An AI user and an AI assistant talk turn by turn.

> [!card]- True or false: Information withholding is a task verification failure in MAST.
> **False.** It is an inter-agent misalignment failure.

> [!card]- True or false: An A2A client discovers a remote agent's skills by calling tools/list.
> **False.** It reads the Agent Card; tools/list is MCP.

> [!card]- Multiple selection: which are limitations of Reflexion? (a) a wrong self-diagnosis misleads later trials (b) needs fine-tuning (c) few reflections fit in context (d) needs thousands of trials
> (a), (c).

> [!card]- Multiple selection: which are true of ReAct? (a) re-plans after a contradicting observation (b) needs fine-tuning (c) thoughts are not executed (d) writes the full plan first
> (a), (c).

> [!card]- Multiple selection: which are true of MetaGPT? (a) follows SOPs (b) roles hand over structured documents (c) coordinates only by free chat (d) agents trained with RL
> (a), (b).

> [!card]- Multiple selection: which are MAST inter-agent misalignment failures? (a) task derailment (b) step repetition (c) information withholding (d) premature termination
> (a), (c). Step repetition is system design; premature termination is task verification.

## Links

- **Course:** [[AGAI - Overview|Course overview]]
- **Related lectures:** [[AGAI-L08 - Tools, Memory and Planning]] (tools, memory, ReAct basics), [[AGAI-L06b - What Would Make a Chatbot an Agent]] (AI agent = LLM + harness; low-level constructs and higher-level directives), [[AGAI-L01 - Agents, Multiagent Systems and Agentic AI]] (LLM agents, ReAct, Reflexion first mentioned)
- **Labs:** [[AGAI-Lab04 - Agent Loops and Multi-Agent Systems]] (A2A, MCP compared with A2A)
- **Concepts:** [[ReAct]], [[Reflexion]], [[Model Context Protocol (MCP)]], [[Agent2Agent Protocol (A2A)]], [[Agent Harness]], [[LLM Agent]], [[Multi-Agent System]], [[Chain-of-Thought Prompting]], [[Self-Refine]], [[Toolformer]], [[Tool Calling]], [[Agent Memory]], [[Partial Observability]], [[Social Dilemma]], [[Pareto Optimality]]
- **Source:** Agentic Artificial Intelligence, Lecture 10, "(ReAct, Reflexion, MCP), Multi-Agent Systems", UvA, 26 November 2026. Context: Assignment 2 notebook and Lab 4 (MAST, A2A).
- **Works cited:** S. Yao et al., "ReAct: Synergizing reasoning and acting in language models", arXiv:2210.03629 (2022), ICLR 2023. N. Shinn et al., "Reflexion: Language agents with verbal reinforcement learning", NeurIPS 2023 (limitations from arXiv 2303.11366). M. Cemri et al., "Why do multi-agent LLM systems fail?", arXiv:2503.13657 (2025): failure mode definitions from its appendix. Model Context Protocol, https://modelcontextprotocol.io/. G. Li et al., "CAMEL: Communicative agents for 'mind' exploration of large language model society", NeurIPS 2023. S. Hong et al., "MetaGPT: Meta programming for a multi-agent collaborative framework", ICLR 2024. S. Abdelnabi, A. Gomaa, S. Sivaprasad, L. Schönherr and M. Fritz, "Cooperation, Competition, and Maliciousness: LLM-Stakeholders Interactive Negotiation". L. Hammond et al., "Multi-Agent Risks from Advanced AI", Cooperative AI Foundation Technical Report 1, arXiv:2502.14143 (2025). J. S. Park et al., "Generative Agents: Interactive Simulacra of Human Behavior", UIST 2023. D. Michailidis, P. Törnberg and F. P. Santos, "From Caricature to Collective Artifact: How Persona Construction Drives Polarization in Generative Social Simulations". J. Piao et al., "Emergence of polarization in networks of large language model agents", *Nature Communications* 17, 11463 (2026). Agent2Agent protocol, https://a2a-protocol.org/. M. Grootendorst and J. Alammar, *An Illustrated Guide to AI Agents* (O'Reilly, 2026).
