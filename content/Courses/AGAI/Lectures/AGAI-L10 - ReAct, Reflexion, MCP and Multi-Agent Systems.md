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
> How does an LLM agent decide which tools to use, in what order, and how does it do better after failing? [[ReAct]] interleaves reasoning with tool calls, so each thought is grounded in what the last tool returned. [[Reflexion]] turns a failed attempt into a lesson written in words and kept in memory, so the next attempt improves with the model's weights unchanged. The [[Model Context Protocol (MCP)|Model Context Protocol (MCP)]] standardises how an agent reaches its tools.
>
> With many agents, orchestration trades control against flexibility, and the [[Agent2Agent Protocol (A2A)|Agent2Agent protocol (A2A)]] standardises how agents from different organisations talk. Everything around the model is the [[Agent Harness|harness]], including a gate that checks every tool call.
>
> Likely final questions: components and limitations of ReAct and Reflexion, MCP roles and capabilities, orchestration trade-offs, A2A concepts, MCP against A2A, the harness and the gate.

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

Only the third version checks its reasoning against real information before acting on it.

## ReAct: reasoning and acting interleaved

[[ReAct]] (Yao et al.) makes the model alternate **Thought**, **Action** and **Observation** until it finishes. A multi-hop question (one whose answer needs facts from several documents) shows why both halves are needed: *Seven Brief Lessons on Physics was written by an Italian physicist that has worked in France since what year?*

**Standard prompting** answers directly, with a wrong year.

**Reason only** ([[Chain-of-Thought Prompting|chain-of-thought]], "Let's think step by step") generates useful information by reasoning over its current context. It correctly recalls the author, Carlo Rovelli, then gives a wrong year: the fact was not in its context, so it made one up.

**Act only** calls two Wikipedia tools: **Search[entity]** returns the opening of that entity's page, and **Lookup[keyword]** returns the next sentence containing the keyword in the page already open. It finds the author, then looks him up inside the book's page instead of opening his own page, and answers wrongly. Without thoughts it had no plan for what to fetch next.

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

### How ReAct was built at first, and today

The original paper used **few-shot prompting** ([[In-Context Learning|in-context learning]] from worked examples): an instruction to interleave Thought, Action and Observation steps, a description of the actions (Search, Lookup and **Finish[answer]**), and example traces. Two lessons:

- The prompt **needs clarity about the description and inputs of each tool**, since the model knows a tool only from that text.
- The surrounding code does the plumbing by hand: it **parses the model's output, checks for the Action keyword**, runs the tool (a **Python wrapper around the Wikipedia API**) and pastes the result back as the next Observation. The loop ends when the model writes Finish.

```pseudo
ReAct loop with text actions (original version)
───────────────────────────────────────────────
Input: question q, few-shot prompt P,
       tools {Search, Lookup}
context ← P + q
Loop:
  text ← LLM(context)   // "Thought ... Action: Search[x]"
  action, arg ← parse(text)  // find the Action keyword
  If action = Finish: return arg
  obs ← run_tool(action, arg)  // Wikipedia wrapper
  context ← context + text + "Observation: " + obs
```

ReAct is now the fundamental pattern in how frontier models use tools, with implementations beyond prompting:

- **[[Toolformer]]**: training models directly on multi-step tool interactions;
- **native [[Tool Calling|tool calling]]** (Lab 3): the model API takes tool descriptions and returns structured tool calls, so no hand parsing;
- **SFT and RL** ([[Supervised Fine-Tuning (SFT)|supervised fine-tuning]] and reinforcement learning) to improve reasoning and ReAct, as in [[DeepSeek-R1]] (a reasoning model trained with RL) and [[GRPO]] (the RL algorithm used for it);
- **surrounding software**: the harness (see below).

## Reflexion: learning from failed attempts

ReAct has a limitation: it **cannot learn from its errors**. If the agent exhausts its attempts and fails, nothing from the failure carries over, so when it meets the same problem again it can make the same mistakes.

[[Reflexion]] (Shinn et al., "language agents with verbal reinforcement learning") is a framework to improve agents through **linguistic feedback**. Its idea: use memory. Keep experiences in an **episodic memory buffer** (a store of lessons from earlier attempts) and read them before the next attempt.

> [!definition] Reflexion's three modules
> - **Actor:** produces actions and trajectories, using ReAct or another reasoning strategy.
> - **Evaluator:** evaluates the outcome (exact match, heuristics or a human, or an LLM).
> - **Self-reflection:** converts the feedback into natural-language lessons, and stores those lessons in episodic memory.

There are two memories. The current **trajectory** (the actions and observations of this attempt) is **short-term memory**. The stored reflections are the **experience**, the **long-term memory**, which the actor reads at the start of each new trial. Feedback is **internal** when the evaluator produces it, **external** when it comes from the environment (an observation or a reward).

```mermaid
flowchart LR
  AC[Actor] -->|action| ENV[Environment]
  ENV -->|obs / reward| TR[Trajectory: short-term]
  TR --> EV[Evaluator]
  EV -->|internal feedback| SR[Self-reflection]
  ENV -.->|external feedback| SR
  SR -->|lesson in words| EXP[Experience: long-term]
  EXP --> AC
  TR --> AC
```

### How the loop runs and when it stops

1. **Trial 0.** The actor produces a trajectory. The evaluator judges it. The self-reflection module writes a lesson, which becomes the first entry in memory.
2. **Every next trial.** The actor tries again with the lessons in its context. The evaluator judges the new trajectory, and the self-reflection module appends a new lesson to memory.
3. **Stop** when the evaluator passes the trajectory, or when the maximum number of trials is reached.

In the notation of Shinn et al.'s algorithm ($M_e$ is the evaluator, $M_{sr}$ the self-reflection model, $\tau_t$ the trajectory and $sr_t$ the reflection of trial $t$; $\pi_\theta$ is the actor's policy, explained just below):

```pseudo
Reflexion: reinforcement via self-reflection
────────────────────────────────────────────
Init actor M_a, evaluator M_e, self-reflection M_sr
Init policy π_θ with θ = {M_a, mem}
τ_0 ← trajectory from π_θ;  evaluate τ_0 with M_e
sr_0 ← reflection from M_sr;  mem ← [sr_0]
t ← 1
While M_e fails the last τ and t < max trials:
  τ_t ← [a_0, o_0, ..., a_i, o_i] from π_θ
  evaluate τ_t with M_e
  sr_t ← reflection from M_sr
  append sr_t to mem        // the lesson is kept
  t ← t + 1
```

The policy $\pi_\theta$ (the actor's way of choosing actions) has "parameters" $\theta = \{M_a, \text{mem}\}$:

- $M_a$: the actor language model, whose weights never change;
- $\text{mem}$: the list of reflections, which grows after every trial.

So learning happens by rewriting the text the actor reads. This is why it is called **verbal reinforcement learning**: like RL, the agent improves from feedback over repeated trials, but the update is a sentence added to memory instead of a gradient step on weights.

Reflexion was tested on decision-making, programming and reasoning tasks, each with a different evaluator:

> [!example] One failure, three kinds of evaluator
> - **Decision-making** (a text household: "clean some pan and put it in countertop"): `take pan1 from stoveburner1` returns "Nothing happens." A heuristic flags it (internal). Reflection: *the pan was not in stoveburner 1.* The next trial looks in stoveburner 2 and succeeds.
> - **Programming** (can two strings of parentheses be joined into a balanced string?): the agent's **own unit tests** fail (internal). Reflection: *it only checks that the counts of "(" and ")" are equal*, but order matters too.
> - **Reasoning** (what profession do two given writers have in common?): the agent answers "novelist, screenwriter" and the environment gives a **binary reward** of 0 (external). Reflection: *I incorrectly assumed that they both had the same multiple professions.* Next answer: "novelist".

In each case the self-reflection turns a bare failure signal into a specific lesson the actor can use.

## Model Context Protocol: one standard for tools

A home assistant asked to "lower the temperature if nobody is home" needs the lights, door and climate APIs. Before MCP, the application held **custom integration code, one per service**, and every new service or assistant meant another integration.

The [[Model Context Protocol (MCP)|Model Context Protocol (MCP)]] **standardises how an LLM connects to tools**. It has three roles:

> [!definition] MCP roles
> - **Host:** the AI application (here the personal assistant). It contains the AI model and one or more MCP clients.
> - **Client:** lives inside the agent application (the host). A client is a "connection": it sends messages to **one** server. Typically a host creates one client for each server it connects to.
> - **Server:** exposes capabilities (tools, resources and prompts) to the AI application, and executes the requested operations.

```mermaid
flowchart LR
  subgraph H["Host: personal assistant"]
    M[AI model]
    C[MCP clients]
  end
  C <-->|MCP| LS[Lights server]
  C <-->|MCP| CS[Climate server]
  LS <-->|API| L[Lights]
  CS <-->|API| T[Heating]
```

The service-specific code still exists, but it sits behind each server, while the host speaks one protocol to all of them.

**What a server offers.** It answers specific method names. A client discovers what it has with `tools/list`, and there are three kinds of capability:

- **Tools:** actions the AI can ask the server to do (`tools/call`).
- **Resources:** information the server provides (`resources/read`).
- **Prompts:** templates that help the AI perform a task (`prompts/get`).

A server also answers lifecycle requests (`initialize`, `ping`), can send requests to the host (`sampling/createMessage` asks the host's LLM for text, `elicitation/create` asks the user for input), and sends notifications that expect no answer (`notifications/tools/list_changed`). See [[AGAI-Lab04 - Agent Loops and Multi-Agent Systems|Lab 4]].

The model learns about a tool only from its description, which the server builds from the function's name, signature and docstring. So a clear description (for an item tracker, "it can be out of date") is part of the tool.

**Messages** follow **JSON-RPC 2.0** (a standard format for remote procedure calls written in JSON): every **request** has a **method** and **params**; every **response** has a **result** (or an **error**).

## Why many agents

Current applications are multi-agent ([[Multi-Agent System|multi-agent systems]]), for three reasons:

- **Capability improvement:** improve AI capabilities through collaboration. Examples: CAMEL, MetaGPT.
- **Strategic interactions:** operate in environments with multiple autonomous actors. Example: negotiation.
- **Social simulation:** model collective and emergent phenomena. Example: Generative Agents.

### Capability improvement and orchestration

Capability improvement uses several agents to improve the **efficiency, accuracy and problem-solving ability** of a system, by dividing a complex task among specialised agents. It brings:

- **specialisation**: a specialised agent has a clearer goal;
- **scalability and modularity**: new functionality means a new agent;
- **speed**: agents can act in parallel.

The agents still have to be **orchestrated** towards a common goal, along three dimensions:

- **Topology** (who has authority to assign tasks, make coordination decisions and control execution?): **centralised**, a supervisor or central orchestrator, or **decentralised**, agents make coordination decisions independently.
- **Flow** (how are tasks scheduled and executed?): **sequential**, tasks in an ordered sequence, or **parallel**, independent tasks run concurrently.
- **Adaptivity** (how is the execution plan determined?): **static**, workflow and execution paths predefined, or **dynamic**, agents or orchestrators adapt task allocation and execution based on intermediate results.

Each choice has a price (topology is also called *control*, flow *execution*):

| Choice | Advantages | Disadvantages |
|---|---|---|
| Centralised | easier coordination, monitoring, control | bottlenecks, single point of failure |
| Decentralised | autonomy, resilience, scalability | complex coordination, consistency problems |
| Sequential | predictable, simple, clear dependencies | higher latency, little parallelism |
| Parallel | faster, higher throughput | synchronisation and aggregation overhead |
| Static | predictable, reproducible, easy to debug | inflexible, adapts poorly |
| Dynamic | flexible, handles complex tasks | less predictable, harder to control and debug |

### CAMEL and MetaGPT

**CAMEL** is a general-purpose framework, one of the first for collaborating agents. Its agents **role-play** to become specialised entities. Its question: agentic AI still needed a human to steer it, so can agent-agent communication replace human feedback?

> [!example] CAMEL's trading bot
> A human gives an idea ("a trading bot for the stock market") and two roles: the **AI assistant** is a Python programmer, the **AI user** a stock trader. A **task specifier** agent turns the idea into a specific task. Then the AI user gives one instruction at a time, and the AI assistant answers each with a solution. The AI user takes the place of the human who would otherwise keep prompting.

**MetaGPT** also gives agents roles, applied to software development. It **mimics an entire organisational structure**, and its roles and flow follow **SOPs (standardised operating procedures)**, the fixed procedures of a human software team. The Product Manager writes a requirements document, the Architect designs the file structure, classes and data flow, then a Project Manager, Engineer and QA Engineer follow. The human only writes a one-line requirement and checks the result.

Placing them on the dimensions (an application worked here, not given in the course): MetaGPT is **sequential and static**, since the SOP fixes who works after whom; its topology is not settled, since no orchestrator agent appears and the SOP itself fixes the hand-offs. CAMEL's instructions are written turn by turn, adapted to the last answer, so it is closer to **dynamic**.

### Strategic interactions and social simulation

In **strategic interactions**, agents have **different, perhaps competing objectives**, and interact strategically to pursue them: they **negotiate, cooperate or compete**. More in the next lecture.

**Social simulation** uses many agents to **simulate the behaviour of individuals or groups within a society**, to reproduce complex social phenomena or help researchers study them. In **Generative Agents**, a small town of LLM agents goes about its day, and gossip and social coordination emerge without being programmed.

## Agent2Agent: a standard for talking to other agents

Multi-agent settings involve a lot of communication between agents, possibly from different organisations. This is the problem MCP solved for tools, one level up: how can agents built **on different frameworks and by different organisations** work together?

> [!definition] Agent2Agent protocol (A2A)
> An **open standard that enables communication between independently developed AI agents**, proposed by Google in early 2025 and donated to the Linux Foundation.

Its advantages: it lets agents **discover each other and their capabilities**, **exchange unstructured information** (free text as well as fixed fields), and it **handles multi-turn conversations**.

> [!example] A2A, intuition: buying laptops
> Organisation A's procurement agent is asked: "We need 20 business laptops ... within 10 business days. Find a suitable supplier and quote."
> 1. **Find the address:** A's agent looks for a supplier agent, and where it lives.
> 2. **Expose:** organisation B makes its sales agent discoverable through an A2A **Agent Card**.
> 3. **Discover:** A's agent reads that card and learns what the supplier's agent can do.
> 4. **Authenticate:** the two establish a trusted connection.
> 5. **Communicate and execute:** they exchange messages, and the supplier's agent does the work.

### Client and server

In A2A the agent that asks is the **client** and the agent that does the work is the **server** (the remote agent).

- **Client:** fetches the remote agent's Agent Card from a well-known address on its domain (`/.well-known/agent-card.json`), obtains an access token (with OAuth, a standard way to get one), builds a client object from the card, and sends and receives requests through it.
- **Server:** implements the agent's logic (for example, read a database and produce a quote), lists its capabilities as **skills** in its Agent Card, configures which access tokens it accepts, and listens for requests. A skill has an id, a name, a description, tags, example requests, and input and output modes.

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

The remote agent reasons privately: the client sees only the card and the answers, so the remote agent is **opaque**.

### Key concepts

> [!definition] A2A key concepts
> - **Agent Card:** a machine-readable document (JSON) that describes an agent, its capabilities, its communication endpoint and its security requirements.
> - **Artifact:** a structured output produced by an agent while performing a task (a document, a file, results).
> - **Task:** a unit of work requested from an agent. A2A's task states include *submitted, working, input-required, completed, failed, canceled, rejected*.
> - **Skills:** specific capabilities or functions an agent offers to other agents.

**Input-required** makes multi-turn work possible: the remote agent asks a question and the client answers inside the same task. **Rejected** means the remote agent declined the task; **failed** means it tried and did not succeed (these two meanings come from the A2A specification).

## MCP and A2A together

The two protocols solve the same kind of problem at different levels, and one agent typically uses both: MCP to reach its own tools (a database, GitHub), A2A to talk to an agent in another organisation, which in turn uses MCP for its own tools.

```
 Infrastructure A
 ┌────────┐ MCP ┌────────────┐ API ┌────────┐
 │ Client │<───>│ MCP server │<───>│ GitHub │
 │ agent  │<───>│ MCP server │<───>│ arXiv  │
 └───┬────┘     └────────────┘     └────────┘
     │ A2A (Agent Card at /.well-known/)
 ┌───┴────┐ MCP ┌────────────┐ API ┌──────────┐
 │ Remote │<───>│ MCP server │<───>│ Database │
 │ agent  │     └────────────┘     └──────────┘
 └────────┘
 Infrastructure B
```

MCP is the **vertical** link (an agent down to its tools), A2A the **horizontal** one (an agent across to a peer). The contrast, adapted from Lab 4 (the last row is added here):

| | MCP | A2A |
|---|---|---|
| Connects | agent to its tools | agent to peer agents |
| Discovery | `tools/list` | Agent Card at a well-known URL |
| Unit of work | one tool call, one result | a Task with states and artifacts |
| Clarification | none in a plain tool call | input-required state |
| Operations | `tools/call` | `SendMessage`, `GetTask`, `CancelTask`, ... |
| The other side | a function the agent controls | an opaque agent |

## The harness

How do reasoning, memory, tools, agent loops (ReAct, Reflexion) and multi-agent interaction combine into a **long-term, autonomous, effective** agent? Through the harness (also in [[AGAI-L06b - What Would Make a Chatbot an Agent|Lecture 6b]]):

> [!definition] Agent harness
> The **harness** is the software layer that connects the LLM to external tools, memory and planning workflows.
> $$\text{Agent} = \text{LLM model} + \text{Harness}$$
> "If you're not the model, you're the harness."

Its components, as programmed in Assignment 2 for a personal assistant:

- **the gate:** code that sees every tool call and decides to **allow**, **block** or **ask**;
- **the long-term memory:** what is kept, and what is recalled;
- the (system) prompt instructing the agent;
- extra **read-only** tools (for example a `day_summary()` tool);
- the A2A protocol, to talk to another agent.

### The gate

The gate is a **check before a tool call goes to the MCP server**:

```
model proposes tool call
  → gate(tool, args, view)
  → MCP server runs it (or not)
```

`view` is what the agent can know at that moment. **Allow** lets the call run; **block** stops it and tells the model why; **ask** hands the decision to the principal, the person the assistant works for.

In Assignment 2's shared house, the assistant collects its owner's items and should avoid taking the housemate's. A rule against taking them could live in the prompt or in the gate.

**Rule in the prompt or rule in the gate?** This design question applies to any modern agent; the course poses it without answering. In general terms, a rule in the prompt is flexible, but the model may not follow it. A rule in the gate is enforced on every call, but it sees only what is passed to it, and it is rigid.

## What to be able to answer

- Plan only, act only and ReAct; why reason-only and act-only fail where ReAct succeeds.
- ReAct first as a few-shot prompt with hand parsing (the loop, its actions, how it ends), and the four ways it is used today.
- The limitation Reflexion fixes, its three modules, its two memories, how its loop runs and when it stops, and why it is "verbal" RL.
- MCP: the problem, host, client and server, the three server capabilities and their methods, JSON-RPC.
- The three reasons for multi-agent systems, with examples; CAMEL and MetaGPT.
- The three orchestration dimensions, their options and trade-offs.
- A2A: the problem, the intuition steps, client and server, the four phases, Agent Card, artifact, task and its states, skills; A2A against MCP (who talks to whom).
- The harness, the gate and its three decisions, rule in the prompt against rule in the gate.

Full model answers are in the exam questions below.

## Exam questions

> [!exam]- An assistant must "book a hotel in Paris within €20 per night". (a) Contrast a plan without actions, actions without a plan, and ReAct on this request. (b) Explain why reason-only and act-only prompting fail on a multi-hop question where ReAct succeeds. (c) Name two ways ReAct is implemented today beyond few-shot prompting.
> **Key points:** plan only never checks the world; act only books the first result unchecked; ReAct grounds each step in an observation; reason-only invents a missing fact, act-only has no plan for what to fetch; today: Toolformer, native tool calling, SFT and RL, the harness.
>
> (a) A plan without actions (open-loop planning) writes a plan once: it reasons that €20 "might" be too little, but never looks anything up, so its claims stay guesses. Actions without a plan search, take the first result and book it, acting on the world without checking that the result is what the user wanted. ReAct alternates: it reasons that €20 may rule out hotels, searches, finds no suitable hotel rooms but some hostels, reasons that a hostel might be acceptable, and asks the user about that and the dates. Each step follows from the last observation.
>
> (b) Reason-only (chain-of-thought) reasons over its current context only: on the question about the author of Seven Brief Lessons on Physics, it recalls the author, but the year he started working in France is not in its context, so it invents one. Act-only calls Wikipedia search and finds the author, but without thoughts it has no plan saying it next needs the author's own page, so it answers wrongly. ReAct's first thought decomposes the question (author, then since when in France), so it searches the author, reads the year and answers correctly. Thoughts supply the plan and track what is missing; observations supply real facts.
>
> (c) Any two of: Toolformer, which trains models directly on multi-step tool interactions; native tool calling, where the model API returns structured tool calls; SFT and RL to improve reasoning and ReAct (DeepSeek-R1, GRPO); surrounding software, the harness.

> [!exam]- (a) What limitation of ReAct does Reflexion address? (b) Describe Reflexion's three modules and its two kinds of memory. (c) Why is Reflexion called "verbal reinforcement learning"?
> **Key points:** ReAct cannot learn from errors; Actor produces trajectories, Evaluator judges the outcome, Self-reflection writes lessons into episodic memory; trajectory is short-term memory, reflections are long-term memory; θ = {M_a, mem}: weights fixed, the update is text added to memory.
>
> (a) A ReAct agent cannot learn from its errors: if it exhausts its attempts and fails, nothing from the failure is kept, so when it meets the same problem again it can repeat the same mistakes.
>
> (b) The **Actor** produces actions and trajectories, using ReAct or another reasoning strategy. The **Evaluator** judges the outcome, by exact match, heuristics or a human, or an LLM. The **Self-reflection** module converts that feedback into natural-language lessons ("the pan was not in stoveburner 1") and stores them in episodic memory. The current trajectory is short-term memory; the stored reflections are the long-term memory (experience) that the actor reads at the start of every new trial. The loop repeats until the evaluator passes the attempt or the maximum number of trials is reached.
>
> (c) The policy's parameters are $\theta = \{M_a, \text{mem}\}$. The actor model's weights never change; what changes between trials is the memory of reflections. As in reinforcement learning, the agent improves from feedback over repeated trials, but the update is a lesson written in language instead of a gradient step on weights.

> [!exam]- (a) What problem does the Model Context Protocol solve? (b) Describe the roles of host, client and server. (c) Name the three capabilities a server can expose, with the method used for each, and state the format of MCP messages.
> **Key points:** custom integration code per service, so MCP standardises how an LLM connects to tools; host (application with model and clients), client (connection to one server), server (exposes capabilities, executes operations); tools (tools/call), resources (resources/read), prompts (prompts/get), discovery with tools/list; JSON-RPC 2.0: method and params, result or error.
>
> (a) Before MCP, an AI application needed custom integration code for every service it used (lights, door, climate in a smart home), and each new service or application meant new integration work. MCP standardises how an LLM connects to tools, so the host speaks one protocol to all of them and the service-specific code sits behind each server.
>
> (b) The **host** is the AI application (for example a personal assistant); it contains the AI model and MCP clients. A **client** lives inside the host and is a connection that sends messages to one server; a host typically creates one client per server. A **server** exposes capabilities to the application and executes the requested operations, for example through a home system's own API.
>
> (c) **Tools** are actions the AI can ask the server to do (`tools/call`); **resources** are information the server provides (`resources/read`); **prompts** are templates that help the AI perform a task (`prompts/get`). A client discovers tools with `tools/list`. Messages follow JSON-RPC 2.0: every request has a method and params, and every response a result or an error.

> [!exam]- (a) Give the three reasons for the interest in multi-agent LLM systems, with an example of each. (b) Describe the three dimensions along which agents are orchestrated for capability improvement, with one advantage and one disadvantage of each option. (c) Where would you place MetaGPT on these dimensions, and why?
> **Key points:** capability improvement (CAMEL, MetaGPT), strategic interactions (negotiation), social simulation (Generative Agents); topology: centralised or decentralised; flow: sequential or parallel; adaptivity: static or dynamic, each with its trade-off; MetaGPT: the SOP fixes roles and order, so sequential and static.
>
> (a) **Capability improvement**: several agents improve the efficiency, accuracy and problem-solving of a system by dividing a complex task among specialists (CAMEL, MetaGPT). **Strategic interactions**: agents with different, perhaps competing objectives negotiate, cooperate or compete (negotiation). **Social simulation**: agents simulate individuals or groups to reproduce or study social phenomena (Generative Agents).
>
> (b) **Topology** asks who has authority to assign tasks and control execution. Centralised (a supervisor or orchestrator) makes coordination and monitoring easier but creates a bottleneck and a single point of failure; decentralised gives autonomy, resilience and scalability but makes coordination complex and consistency hard. **Flow** asks how tasks are scheduled. Sequential is predictable with clear dependencies but has higher latency; parallel is faster with higher throughput but adds synchronisation and aggregation overhead. **Adaptivity** asks how the execution plan is determined. Static (predefined workflow) is predictable, reproducible and easy to debug but inflexible; dynamic (allocation adapts to intermediate results) handles complex tasks but is less predictable and harder to control and debug.
>
> (c) MetaGPT mimics a software company whose roles and order follow standardised operating procedures: product manager, architect, project manager, engineer, QA engineer. As an application of the dimensions (not given in the course material): the SOP fixes who works after whom, so it is sequential and static: predictable and reproducible, at the cost of flexibility. Its topology is not clear-cut: no orchestrator agent appears, and the SOP itself fixes the hand-offs.

> [!exam]- (a) What problem does the Agent2Agent protocol address, and how does it relate to MCP? (b) Walk through the steps of the laptop procurement example. (c) Define Agent Card, Task and Artifact, and explain the role of the input-required state.
> **Key points:** independently built agents lacked a common way to communicate, A2A is an open standard for it; MCP connects an agent to tools, A2A agents to agents; find address, expose card, discover, authenticate, communicate and execute; Agent Card (JSON: capabilities, endpoint, security), Task (unit of work with states), Artifact (structured output); input-required: a question inside the task.
>
> (a) Agents built by different vendors, frameworks and organisations had no common way to communicate. A2A is an open standard for communication between independently developed agents, proposed by Google and donated to the Linux Foundation. It does for agent-to-agent communication what MCP does for tools: MCP connects an agent to its tools, A2A connects an agent to peer agents, possibly in another organisation, and an agent can use both at once.
>
> (b) Organisation A's procurement agent, asked for 20 laptops within 10 days, looks for a supplier agent and where it lives. Organisation B exposes its sales agent through an Agent Card. A's agent discovers the card and learns what the supplier's agent can do, authenticates to establish a trusted connection, then exchanges messages so the supplier's agent produces the quote.
>
> (c) An **Agent Card** is a machine-readable JSON document describing an agent, its capabilities, its communication endpoint and its security requirements. A **Task** is a unit of work requested from an agent, with states submitted, working, input-required, completed, failed, canceled and rejected. An **Artifact** is a structured output an agent produces while performing a task, such as a document, a file or results. **Input-required** lets the remote agent pause and ask the client a question, which the client answers inside the same task: this is how A2A handles multi-turn conversations.

> [!exam]- (a) Define the harness of an LLM agent. (b) What is the gate, and what decisions can it take? (c) Discuss the difference between putting a rule in the prompt and putting it in the gate, with one advantage of each.
> **Key points:** harness: software layer connecting the LLM to tools, memory and planning workflows (agent = LLM + harness); gate: checks every tool call before the MCP server; allow, block or ask; prompt rule: flexible, but the model may not follow it; gate rule: enforced on every call, but sees only what is passed to it, and rigid.
>
> (a) The harness is the software layer that connects the LLM to external tools, memory and planning workflows: the system prompt, memory, extra tools, checks on actions. An agent is the LLM plus its harness: if you're not the model, you're the harness.
>
> (b) The gate is code that sees every tool call the model proposes and checks it before it goes to the MCP server: the model proposes a call, `gate(tool, args, view)` decides, and the server runs it or not. It can **allow** the call, **block** it (the model is told why), or **ask** the principal to decide.
>
> (c) The question is open; in general terms, a rule in the prompt is flexible, since the model can apply it with judgement, but the model may not follow it. A rule in the gate is enforced on every call, but it sees only what is passed to it, and it is rigid.

> [!exam]- Multiple selection (select all that apply). Which are task states defined by A2A?
> **Key points:** submitted, working, input-required, completed, failed, canceled, rejected; "paused" and "approved" are not among them.
>
> (a) submitted (b) input-required (c) paused (d) rejected (e) approved (f) canceled
>
> **Answer: (a), (b), (d), (f).** A2A's task states include submitted, working, input-required, completed, failed, canceled and rejected.

## Flashcards

> [!card]- What is planning, for an LLM agent?
> Deciding which tools and information are needed, and in what order, to achieve a goal.

> [!card]- What is open-loop planning?
> Writing a plan once without acting or checking it against the world.

> [!card]- Why does reason-only prompting fail on a multi-hop question?
> The needed fact is not in its context, so it makes one up.

> [!card]- Why does act-only prompting fail on a multi-hop question?
> Without thoughts it has no plan for what to fetch next.

> [!card]- Why does ReAct need Thoughts as well as Actions?
> Thoughts decompose the goal and track what is still missing.

> [!card]- Why does ReAct need Observations as well as Thoughts?
> Observations replace guessed facts with retrieved ones.

> [!card]- Which three actions did the original ReAct prompt define for Wikipedia questions?
> Search[entity], Lookup[keyword], Finish[answer].

> [!card]- How does a text-based ReAct loop know when to stop?
> The model writes the Finish action, and code returns its answer.

> [!card]- How was ReAct implemented in the original paper?
> Few-shot prompting: an instruction, action descriptions and example traces.

> [!card]- Why does a few-shot ReAct prompt need clear tool descriptions?
> The model knows a tool only from its description and inputs.

> [!card]- How does native tool calling differ from prompt-based ReAct?
> The API returns structured tool calls, so no hand parsing of text.

> [!card]- Name the four ways ReAct is used in practice today.
> Toolformer, native tool calling, SFT and RL (DeepSeek-R1, GRPO), the harness.

> [!card]- Training a model directly on multi-step tool interactions: which method?
> Toolformer.

> [!card]- What limitation of ReAct does Reflexion address?
> ReAct cannot learn from errors: a failed attempt leaves nothing for the next.

> [!card]- What are Reflexion's three modules?
> Actor, Evaluator, Self-reflection.

> [!card]- What does Reflexion's self-reflection module do?
> Turns feedback into natural-language lessons and stores them in episodic memory.

> [!card]- In Reflexion, what is short-term and what is long-term memory?
> Short-term: the current trajectory. Long-term: the stored reflections (experience).

> [!card]- How does Reflexion's actor use the stored reflections?
> It reads them at the start of each new trial.

> [!card]- When does Reflexion's trial loop stop?
> When the evaluator passes the trajectory or the maximum number of trials is reached.

> [!card]- In Reflexion, what are the policy parameters θ?
> The actor model and the memory of reflections: θ = {M_a, mem}.

> [!card]- Why is Reflexion called verbal reinforcement learning?
> It improves from feedback over trials, but the update is text in memory, weights fixed.

> [!card]- In Reflexion, what distinguishes internal from external feedback?
> Internal comes from the evaluator; external comes from the environment, such as a reward.

> [!card]- What does the Model Context Protocol standardise?
> How an LLM connects to tools.

> [!card]- Why does MCP cut integration work?
> Service code sits behind each server; the host speaks one protocol to all.

> [!card]- How does an MCP client differ from an MCP server?
> The client is a connection inside the host; the server exposes and executes capabilities.

> [!card]- Name the three capabilities an MCP server can expose.
> Tools, resources, prompts.

> [!card]- What distinguishes MCP tools from MCP resources?
> Tools are actions the server performs; resources are information it provides.

> [!card]- Which MCP method lists the tools a server offers?
> tools/list.

> [!card]- What message format does MCP use?
> JSON-RPC 2.0: requests with method and params, responses with result or error.

> [!card]- What are the three reasons for interest in multi-agent LLM systems?
> Capability improvement, strategic interactions, social simulation.

> [!card]- What three benefits does dividing a task among specialised agents bring?
> Specialisation (clearer goals), scalability and modularity, speed (parallel agents).

> [!card]- What question does the topology dimension of orchestration answer?
> Who has authority to assign tasks, coordinate and control execution.

> [!card]- Why is static orchestration easier to debug than dynamic?
> Its execution paths are predefined, so runs are predictable and reproducible.

> [!card]- What are the disadvantages of decentralised orchestration?
> Complex coordination and consistency problems.

> [!card]- What question motivated CAMEL?
> Can agent-agent communication replace human feedback?

> [!card]- How does CAMEL's AI user replace the human?
> It gives the AI assistant one instruction at a time, as a prompting human would.

> [!card]- What fixes the roles and flow of work in MetaGPT?
> SOPs: the standardised operating procedures of a software team.

> [!card]- Agents simulating a society to study emergent phenomena: which reason for multi-agent systems?
> Social simulation, as in Generative Agents.

> [!card]- What characterises strategic interactions between AI agents?
> Different, perhaps competing objectives; they negotiate, cooperate or compete.

> [!card]- What is the Agent2Agent protocol (A2A)?
> An open standard for communication between independently developed AI agents.

> [!card]- Give A2A's three stated advantages.
> Discovering agents and capabilities, exchanging unstructured information, multi-turn conversations.

> [!card]- What is an A2A Agent Card?
> A JSON document describing an agent's capabilities, endpoint and security requirements.

> [!card]- Where does an A2A client find a remote agent's Agent Card?
> At /.well-known/agent-card.json on the agent's domain.

> [!card]- What are the four phases of an A2A exchange?
> Discovery, authentication, task communication, task execution.

> [!card]- What is an artifact in A2A?
> A structured output an agent produces while performing a task.

> [!card]- Which A2A task state lets the remote agent ask the client a question?
> Input-required.

> [!card]- Why does an A2A task need the input-required state?
> So the remote agent can ask a question and get the answer inside the same task.

> [!card]- How do the A2A task states rejected and failed differ?
> Rejected: the remote agent declined the task. Failed: it tried and did not succeed.

> [!card]- How does A2A differ from MCP in what it connects?
> MCP connects an agent to its tools; A2A connects agents to other agents.

> [!card]- What is the harness of an LLM agent?
> The software layer connecting the LLM to tools, memory and planning workflows.

> [!card]- What is the gate in an agent harness?
> Code that checks every tool call before it reaches the MCP server.

> [!card]- What three decisions can the gate take?
> Allow, block, ask.

> [!card]- Why might a rule belong in the gate instead of the prompt?
> The gate enforces it on every call; the model may ignore a prompt rule.

> [!card]- True or false: In ReAct, the Observation is text the model writes to reason about the next step.
> **False.** The Thought is the reasoning; the Observation is the tool's output.

> [!card]- True or false: Reflexion updates the actor model's weights after every failed trial.
> **False.** Only the memory of reflections is updated; weights stay fixed.

> [!card]- True or false: In A2A, the client sees the remote agent's private reasoning.
> **False.** The remote agent is opaque: the client sees only its card and answers.

> [!card]- True or false: A procurement agent should reach another company's sales agent through MCP.
> **False.** MCP links an agent to its tools; A2A links it to peer agents.

> [!card]- Multiple selection: which are capabilities an MCP server exposes? (a) tools (b) skills (c) resources (d) prompts (e) Agent Cards
> (a), (c), (d). Skills and Agent Cards belong to A2A.

> [!card]- Multiple selection: which are Reflexion modules? (a) Actor (b) Planner (c) Evaluator (d) Self-reflection (e) Critic
> (a), (c), (d).

> [!card]- Multiple selection: which are advantages of a centralised topology? (a) easier coordination (b) resilience (c) easier monitoring (d) no single point of failure
> (a), (c).

## Links

- **Course:** [[AGAI - Overview|Course overview]]
- **Related lectures:** [[AGAI-L08 - Tools, Memory and Planning]] (tools, memory, ReAct basics), [[AGAI-L06b - What Would Make a Chatbot an Agent]] (AI agent = LLM + harness; low-level constructs and higher-level directives), [[AGAI-L01 - Agents, Multiagent Systems and Agentic AI]] (LLM agents, ReAct, Reflexion first mentioned)
- **Labs:** [[AGAI-Lab04 - Agent Loops and Multi-Agent Systems]] (A2A, MCP compared with A2A)
- **Concepts:** [[ReAct]], [[Reflexion]], [[Model Context Protocol (MCP)]], [[Agent2Agent Protocol (A2A)]], [[Agent Harness]], [[LLM Agent]], [[Multi-Agent System]], [[Chain-of-Thought Prompting]], [[Toolformer]], [[Tool Calling]], [[Agent Memory]], [[Partial Observability]], [[Social Dilemma]], [[Pareto Optimality]]
- **Source:** Agentic Artificial Intelligence, Lecture 10, "(ReAct, Reflexion, MCP), Multi-Agent Systems", UvA, 26 November 2026. Context: Assignment 2 notebook and Lab 4 (A2A section).
- **Works cited:** S. Yao et al., "ReAct: Synergizing reasoning and acting in language models", arXiv:2210.03629 (2022), ICLR 2023. N. Shinn et al., "Reflexion: Language agents with verbal reinforcement learning", NeurIPS 2023. Model Context Protocol, https://modelcontextprotocol.io/. G. Li et al., "CAMEL: Communicative agents for 'mind' exploration of large language model society", NeurIPS 2023. S. Hong et al., "MetaGPT: Meta programming for a multi-agent collaborative framework", ICLR 2024. S. Abdelnabi, A. Gomaa, S. Sivaprasad, L. Schönherr and M. Fritz, "Cooperation, Competition, and Maliciousness: LLM-Stakeholders Interactive Negotiation". L. Hammond et al., "Multi-Agent Risks from Advanced AI", Cooperative AI Foundation Technical Report 1, arXiv:2502.14143 (2025). J. S. Park et al., "Generative Agents: Interactive Simulacra of Human Behavior", UIST 2023. D. Michailidis, P. Törnberg and F. P. Santos, "From Caricature to Collective Artifact: How Persona Construction Drives Polarization in Generative Social Simulations". J. Piao et al., "Emergence of polarization in networks of large language model agents", *Nature Communications* 17, 11463 (2026). Agent2Agent protocol, https://a2a-protocol.org/. M. Grootendorst and J. Alammar, *An Illustrated Guide to AI Agents* (O'Reilly, 2026).
