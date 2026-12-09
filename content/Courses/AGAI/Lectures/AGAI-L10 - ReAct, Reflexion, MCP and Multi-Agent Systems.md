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
> How does an LLM agent decide which tools to use, in what order, and how does it do better after failing? [[ReAct]] interleaves reasoning with tool calls, so each thought is grounded in what the last tool returned. [[Reflexion]] turns a failed attempt into a lesson written in words and kept in memory, so the next attempt improves with the weights unchanged. The [[Model Context Protocol (MCP)|Model Context Protocol (MCP)]] standardises how an agent reaches its tools.
>
> With many agents, orchestration trades control against flexibility, and the [[Agent2Agent Protocol (A2A)|Agent2Agent protocol (A2A)]] standardises how agents from different organisations talk. Everything around the model is the [[Agent Harness|harness]], including a gate that checks every tool call.
>
> It feeds the final exam, whose format is not announced.

## Planning: which tools, in what order

Reasoning, memory and tools (see [[AGAI-L08 - Tools, Memory and Planning|Lecture 8]]) come together in **planning**: deciding which tools and which information an [[LLM Agent|LLM agent]] needs, and in what order, to achieve a goal.

The running example is a request to an AI assistant: *book a hotel in Paris within €20 per night.* There are three ways the assistant could handle it.

**A plan without actions** (open-loop planning, as in Lab 3: the plan is written once and never checked against the world). The model writes, among other things, "A budget of €20 per night *might* be too low for a private hotel room in Paris." Sensible, but "might" is a guess: nothing was looked up.

**Actions without a plan.** The agent searches (`search_hotels(city="Paris", max_price_per_night=20, currency="EUR")`), selects the first result (`get_listing_details(...)`) and tries to book it (`book_listing(...)`). It acts on the real world, but never checks whether the first result is what the user wanted.

**ReAct** (reasoning and acting):

> [!example] The hotel request with ReAct
> **Reason:** I need dates to check availability, and €20 per night may rule out private hotel rooms.
> **Action:** search Paris accommodation under €20 per night.
> **Observation:** suppose the search returns no suitable private hotel rooms, but does show some hostels.
> **Reason:** the original request may still be achievable if a hostel is acceptable. I should clarify before going further.
> **Action:** ask whether the user would consider a hostel or accommodation outside central Paris, and request the dates.

Only the third version checks its reasoning against real information before acting on it.

## ReAct: reasoning and acting interleaved

[[ReAct]] (Yao et al., 2022) makes the model alternate **Thought**, **Action** and **Observation** until it finishes. A comparison on a HotpotQA question (multi-hop question answering: the answer needs facts from several documents) shows why both halves are needed. The question: *Seven Brief Lessons on Physics was written by an Italian physicist that has worked in France since what year?*

**Standard prompting** answers directly: 1986. Wrong.

**Reason only** ([[Chain-of-Thought Prompting|chain-of-thought]], "Let's think step by step") generates useful information by reasoning over its current context. It correctly recalls that the author is Carlo Rovelli, then states that Rovelli has worked in France since 1990. Wrong: the fact it needed was not in its context, so it made one up.

**Act only** calls external tools on Wikipedia: **Search[entity]** returns the first paragraph of that entity's page (the paper: the first five sentences), **Lookup[keyword]** the next sentence containing the keyword in the page already open. It finds that the book is by Rovelli, then looks up "Carlo Rovelli" inside the same book page, gets the same sentence back, and finishes with 1983. Wrong: without thoughts it never planned to open Rovelli's own page.

**ReAct** succeeds:

> [!example] ReAct on HotpotQA (Yao et al.)
> **Thought 1:** I need to search Seven Brief Lessons on Physics, find its author, then find when the author has worked in France since.
> **Act 1:** Search[Seven Brief Lessons on Physics]
> **Obs 1:** ... a short book by the Italian physicist Carlo Rovelli ...
> **Thought 2:** The author is Carlo Rovelli. I need to search Carlo Rovelli next and find when he has worked in France since.
> **Act 2:** Search[Carlo Rovelli]
> **Obs 2:** ... has worked in Italy, the United States and, since 2000, in France ...
> **Thought 3:** Carlo Rovelli has worked in France since 2000. So the answer is 2000.
> **Act 3:** Finish[2000]

The thoughts decompose the question and keep track of what is still missing, which tells the agent what to fetch next; the observations replace guessed facts with retrieved ones.

### How ReAct was built in 2023

The original paper used **few-shot prompting** ([[In-Context Learning|in-context learning]] from worked examples): an instruction to "solve a question answering task with interleaving Thought, Action, Observation steps", a description of the three actions (Search, Lookup and **Finish[answer]**), and complete example traces. Two lessons come with it. The prompt **needs clarity about the description and inputs of each tool**, since the model knows a tool only from that text. And the surrounding code has to do the plumbing by hand: **parse the LLM's output, check for the Action keyword, and call a Python wrapper around the Wikipedia API**, then paste the result back as the next Observation.

```pseudo
Algorithm: ReAct loop with text actions (2023 style)
──────────────────────────────────────────────────
Input: question q, few-shot prompt P, tools {Search, Lookup}
context ← P + q
Loop:
  text ← LLM(context)                     // model writes "Thought ... Action: Search[x]"
  action, arg ← parse(text)               // look for the Action keyword
  If action = Finish: return arg
  observation ← run_tool(action, arg)     // e.g. Wikipedia API wrapper
  context ← context + text + "Observation: " + observation
```

### How ReAct is used today

ReAct is now the fundamental pattern in how frontier models use tools, with implementations beyond prompting:

- **[[Toolformer]]**: training models directly on multi-step tool interactions;
- **native [[Tool Calling|tool calling]]** (example in Lab 3): the model API takes tool descriptions and returns tool calls in a structured form, so no hand parsing;
- **SFT and RL** ([[Supervised Fine-Tuning (SFT)|supervised fine-tuning]] and reinforcement learning) to improve reasoning and ReAct, as in [[DeepSeek-R1]] (a reasoning model trained with RL) and [[GRPO]] (the RL algorithm used for it);
- **surrounding software**: the harness (example in Assignment 2; see below).

## Reflexion: learning from failed attempts

ReAct has a limitation: it **cannot learn from its errors**. Suppose the agent exhausts its attempts and fails. When it meets the same problem again, nothing from the failure carries over, so it can make the same mistakes.

[[Reflexion]] (Shinn et al., 2023, "language agents with verbal reinforcement learning") is a framework to improve agents through **linguistic feedback**. Its idea: use memory. Keep experiences in an **episodic memory buffer** (a store of lessons from earlier attempts, or episodes) and read them before the next attempt.

### Actor, evaluator and self-reflection

> [!definition] Reflexion's modules (Shinn et al.)
> - **Actor:** produces actions and trajectories, using ReAct or another reasoning strategy.
> - **Evaluator:** evaluates the outcome (by exact match, heuristics or a human, or an LLM; the paper's own experiments use no human evaluator).
> - **Self-reflection:** converts the feedback into natural-language lessons, and stores those lessons in episodic memory.

The modules use two memories. The current **trajectory** (the actions and observations of this attempt) is **short-term memory**. The stored reflections are the **experience**, the **long-term memory**. Feedback is **internal** when the evaluator produces it, **external** when it comes from the environment (an observation or a reward).

```mermaid
flowchart LR
  ENV[Environment] -->|obs / reward| TR["Trajectory (short-term memory)"]
  TR --> EV["Evaluator (LM)"]
  EV -->|internal feedback| SR["Self-reflection (LM)"]
  ENV -.->|external feedback| SR
  SR -->|reflective text| EXP["Experience (long-term memory)"]
  EXP --> AC["Actor (LM)"]
  TR --> AC
  AC -->|action| ENV
```

### The algorithm

```pseudo
Algorithm: Reinforcement via self-reflection (Reflexion)
─────────────────────────────────────────────────────────
Initialize Actor M_a, Evaluator M_e, Self-Reflection M_sr
Initialize policy π_θ(a_i | s_i), with θ = {M_a, mem}
Generate initial trajectory τ_0 using π_θ
Evaluate τ_0 using M_e
Generate initial self-reflection sr_0 using M_sr
mem ← [sr_0]
t ← 1                                                   // trial 0 is done
While M_e does not pass the last trajectory and t < max trials:
  Generate τ_t = [a_0, o_0, ..., a_i, o_i] using π_θ   // actions and observations
  Evaluate τ_t using M_e
  Generate self-reflection sr_t using M_sr
  Append sr_t to mem                                    // the lesson is kept
  t ← t + 1
Return
```

(Shinn et al.'s Algorithm 1 writes "or", which would never stop on a failing task, so "and" is meant.)

The policy's "parameters" are $\theta = \{M_a, \text{mem}\}$:

- $M_a$: the actor language model, whose weights never change;
- $\text{mem}$: the list of reflections, which grows after every trial.

So learning happens by rewriting the text the actor reads. This is why it is called **verbal reinforcement learning**: like RL, the agent improves from a reward signal over repeated trials, but the update is a sentence added to memory instead of a gradient step on weights.

### Reflexion on a household task, code and a reasoning question

Reflexion was tested on decision-making, programming and reasoning tasks (Shinn et al.):

**Decision-making** (a text-based household: "clean some pan and put it in countertop"). The agent tries `take pan1 from stoveburner1` and gets "Nothing happens.": it acted on an object that was not where it believed. A rule or LM heuristic flags this as a hallucination. Reflection: *I tried to pick up the pan in stoveburner 1, but the pan was not in stoveburner 1.* Next trial: `take pan 1 from stoveburner 2`, and the task succeeds.

**Programming** (decide whether two strings of parentheses can be joined into a balanced string). The first function only compares counts of "(" and ")". **Self-generated unit tests** fail. Reflection: *wrong because it only checks if the total count of open and close parentheses is equal*, while the order of the parentheses matters too. The next version checks whether either concatenation (first then second, or second then first) is balanced.

**Reasoning** (what profession do John Lanchester and Alan Dean Foster have in common?). The agent answers "novelist, screenwriter" and the environment gives a **binary reward** of 0. Reflection: *I incorrectly assumed that they both had the same multiple professions.* Next answer: "novelist".

The evaluator differs per task. The heuristic and the self-generated tests are **internal** feedback; the environment's binary reward is **external** feedback. The shared step turns a bare failure signal into a specific lesson.

## Model Context Protocol: one standard for tools

Take a home assistant asked to "set the temperature to decrease if nobody is home": it needs the smart lights API, the smart door API and the smart climate API. Before MCP, the application held **custom integration code, one per home service**, and every new service or new assistant meant writing another integration.

The [[Model Context Protocol (MCP)|Model Context Protocol (MCP)]] **standardises how an LLM connects to tools**. (Released in November 2024, see [[AGAI-L08 - Tools, Memory and Planning|Lecture 8]].) It has three roles:

> [!definition] MCP roles
> - **Host:** the AI application (here the personal assistant). It contains the AI model and one or more MCP clients.
> - **Client:** lives inside the agent application (the host). A client is a "connection": it sends messages to **one** server. Typically a host creates one client for each server it connects to.
> - **Server:** exposes capabilities (tools, resources and prompts) to the AI application, and executes the requested operations.

```mermaid
flowchart LR
  U[User] -->|request| H
  subgraph H["MCP host (personal assistant)"]
    M[AI model]
    C[MCP clients]
  end
  C <-->|"MCP: discover and call tools"| LS[Lights server]
  C <-->|MCP| DS[Door server]
  C <-->|MCP| CS[Climate server]
  LS <-->|API| L[Lights]
  DS <-->|API| D[Door lock]
  CS <-->|API| T[Heating]
```

The integration code still exists, but it now sits behind each server, while the host speaks one protocol to all of them.

### What a server offers

A server responds to specific method names. It lists what it has (for example `tools/list`) and offers three kinds of capability:

- **Tools:** actions the AI can ask the server to do (`tools/call`).
- **Resources:** information the server provides (`resources/read`).
- **Prompts:** templates that help the AI perform a task (`prompts/get`).

Besides these three, a server answers lifecycle requests (`initialize`, `ping`), can send requests the other way, to the host (`sampling/createMessage` asks the host's LLM to generate text, `elicitation/create` asks the user for input), and sends notifications that expect no answer (`notifications/tools/list_changed` when its tool list changes, `notifications/progress` on a long task). [[AGAI-Lab04 - Agent Loops and Multi-Agent Systems|Lab 4]] goes through them over JSON-RPC.

In Python, a server can be a few lines with the FastMCP helper from the official MCP library:

```python
server = FastMCP('smart-home')

@server.tool()
def find_item(name: str) -> str:
    """Item tracker: the room where a tagged item was last seen (it can be out of date).

    Args:
        name: the item, e.g. 'glasses' or 'red keys'
    """
    return STATE['home'].find_item(name)
```

The decorator registers the function as a tool. As the course notebooks put it, the server builds the tool's description and input schema from its name, signature and docstring, which is all the model ever learns about it. So the 2023 lesson still holds: a clear description ("it can be out of date") is part of the tool.

### Messages

MCP messages follow **JSON-RPC 2.0** (a standard format for remote procedure calls written in JSON):

- every **request** has a **method** and **params**;
- every **response** has a **result** (or an **error**).

> [!example] A tool call as a JSON-RPC message (illustration, not from the lecture)
> Request: `{"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "find_item", "arguments": {"name": "glasses"}}}`
> Response: `{"jsonrpc": "2.0", "id": 7, "result": {"content": [{"type": "text", "text": "bedroom"}]}}`

## Why many agents

Current applications are multi-agent ([[Multi-Agent System|multi-agent systems]]), for three reasons:

- **Capability improvement:** improve AI capabilities through collaboration. Examples: CAMEL, MetaGPT.
- **Strategic interactions:** operate in environments with multiple autonomous actors. Example: negotiation.
- **Social simulation:** model collective and emergent phenomena. Example: Generative Agents.

### Capability improvement and orchestration

Capability improvement means using multiple AI agents to improve the **efficiency, accuracy and problem-solving ability** of an AI system, by dividing complex tasks among specialised agents. It brings:

- **specialisation**: a specialised agent has a clearer goal;
- **scalability and modularity**: new functionality means adding a new agent;
- **speed**: agents can act in parallel.

The agents still have to be **orchestrated** towards a common goal, along three dimensions:

- **Topology** (who has authority to assign tasks, make coordination decisions and control execution?): **centralised**, with a supervisor or central orchestrator, or **decentralised**, where agents make coordination decisions independently.
- **Flow** (how are tasks scheduled and executed?): **sequential**, tasks in an ordered sequence, or **parallel**, independent tasks run concurrently.
- **Adaptivity** (how is the execution plan determined?): **static**, workflow and execution paths predefined, or **dynamic**, agents or orchestrators adapt task allocation and execution based on intermediate results.

Each choice has a price (topology is also called *control*, and flow *execution*):

| Dimension | Choice | Advantages | Disadvantages |
|---|---|---|---|
| Topology | Centralised | easier coordination, monitoring, control | bottlenecks, single point of failure |
| Topology | Decentralised | autonomy, resilience, scalability | complex coordination, consistency problems |
| Flow | Sequential | predictable, simple, clear dependencies | higher latency, little parallelism |
| Flow | Parallel | faster, higher throughput | synchronisation and aggregation overhead |
| Adaptivity | Static | predictable, reproducible, easy to debug | inflexible, adapts poorly |
| Adaptivity | Dynamic | flexible, handles complex tasks | less predictable, harder to control and debug |

### CAMEL: two agents role-play a task

**CAMEL** ("Communicative Agents for 'Mind' Exploration of Large Language Model Society", Li et al., 2023) is a general-purpose framework, one of the first frameworks for collaborating agents. Its agents **role-play** to become specialised entities that collaborate. The motivation: advances in agentic AI still required human intervention to steer the model. Can agent-agent communication replace human feedback?

> [!example] CAMEL's trading bot
> A human gives an idea ("develop a trading bot for the stock market") and two roles: the **AI assistant** is a Python programmer, the **AI user** a stock trader. A **task specifier** agent turns the idea into a specific task (a bot that trades on sentiment analysis of social media). In the **role-playing session** the AI user gives one instruction at a time ("Install the necessary Python libraries..."), and the AI assistant answers with a solution ending in "Next request."

The AI user takes the place of the human who would otherwise keep prompting the assistant.

### MetaGPT: an organisation with standard procedures

**MetaGPT** (Hong et al., 2024) also uses agents with different roles, applied to software development. It **mimics an entire organisational structure**, and its roles and flow follow **SOPs (standardised operating procedures)**, the fixed procedures of a human software team. For example, the Product Manager writes a requirements document listing features and user needs, and the System Architect designs the file structure, classes and data flow before coding begins.

```mermaid
flowchart LR
  R["one-line requirement: 'Write a classic and simple Flappy Bird game'"] --> PM[Product Manager]
  PM -->|requirement document| AR[Architect]
  AR -->|system design| PJ[Project Manager]
  PJ -->|tasks| EN[Engineer]
  EN -->|code| QA[QA Engineer]
  QA -->|tests| AC[acceptance check by the human boss]
```

The human only writes the one-line requirement at the start and does the acceptance check at the end.

On the orchestration dimensions (an application worked here, not given in the lecture): MetaGPT is **sequential and static**, since the SOP fixes who works after whom; its topology is not settled by the lecture, since no orchestrator agent appears and the SOP itself fixes the hand-offs. CAMEL's instructions are written turn by turn, adapted to the last answer, so it is closer to **dynamic**; its topology is debatable, since the AI user directs and the AI assistant executes.

### Strategic interactions

In strategic interactions, AI agents have **different, perhaps competing objectives**, and interact strategically to pursue them: they **negotiate, cooperate or compete**. This is the setting of Assignment 2. An example is LLM agents negotiating as stakeholders (Abdelnabi et al.); more in the next lecture.

### Social simulation

Social simulation uses multiple AI agents to **simulate the behaviour of individuals or groups within a society**, to reproduce complex social phenomena or help researchers study them. The best-known example is **Generative Agents** (Park et al.): a small town of LLM agents going about their day and talking to each other, where gossip and coordinating on a shared event emerged without being programmed. Other work studies how polarisation emerges in such simulations; this continues in the lecture after next.

## Agent2Agent: a standard for talking to other agents

All the multi-agent examples involve a lot of communication between agents, possibly from different organisations. This is the same problem MCP solved for tools, one level up: how can agents built **on different frameworks and by different organisations** work together, whatever their underlying architecture?

> [!definition] Agent2Agent protocol (A2A)
> An **open standard that enables communication between independently developed AI agents**, proposed by Google in early 2025 and donated to the Linux Foundation.

Its advantages: it lets agents **discover each other and their capabilities**, lets them **exchange unstructured information** (free text as well as fixed fields), and **handles multi-turn conversations**.

> [!example] A2A, intuition: buying laptops
> Request to organisation A's procurement agent: "We need 20 business laptops, with 16 GB RAM, 512 GB SSD, within 10 business days. Find a suitable supplier and quote."
> 1. **Get the address:** A's procurement agent looks for a supplier agent: which one to contact, and the URL where it lives.
> 2. **Expose:** organisation B makes its sales agent discoverable through an A2A **Agent Card**.
> 3. **Discover:** it fetches and reads that agent's card, and learns what the supplier's agent can do.
> 4. **Authenticate:** the two establish a trusted connection.
> 5. **Communicate and execute:** they exchange messages, and the supplier's agent does the work.

### Client and server

The **client** fetches the supplier's Agent Card from a well-known address on its domain (`/.well-known/agent-card.json`; older versions of A2A use `/.well-known/agent.json`), obtains an access token (with OAuth, a standard way to obtain one), builds a client object in code from the card, and sends and receives requests through it.

The **server** implements the agent's logic (for example, retrieve data from a database and produce a quote), defines its capabilities as skills in its Agent Card, configures which access tokens it accepts, and starts listening on a port. A skill:

```python
quotation_skill = AgentSkill(
    id="product-quotation",
    name="Product Quotation",
    description="Provides corporate equipment quotations.",
    tags=["procurement", "quotation", "laptops"],
    examples=["Request a quotation for 20 laptops"],
    input_modes=["text/plain"],
    output_modes=["text/plain"],
)
```

The whole exchange in four phases:

```mermaid
sequenceDiagram
  participant C as Client agent
  participant R as Remote agent
  Note over C,R: Discovery
  C->>R: GET /.well-known/agent-card.json
  R-->>C: Agent Card
  Note over C,R: Authentication
  C->>R: credentials (e.g. OAuth 2.0)
  R-->>C: access granted
  Note over C,R: Task communication
  C->>R: task "Book a train ticket to Brussels"
  Note over R: Task execution: the remote agent reasons privately
  R-->>C: status completed, with the content
```

The client sees only the card and the answers; Lab 4 calls the remote agent **opaque**.

### Key concepts

> [!definition] A2A key concepts
> - **Agent Card:** a machine-readable document (JSON) that describes an agent, its capabilities, its communication endpoint and its security requirements.
> - **Artifact:** a structured output produced by an agent while performing a task (a document, a file, results).
> - **Task:** a unit of work requested from an agent. A2A's task states include *submitted, working, input-required, completed, failed, canceled, rejected*.
> - **Skills:** specific capabilities or functions an agent offers to other agents.

**Input-required** makes multi-turn work possible: the remote agent asks a question and the client answers inside the same task (Lab 4). **Rejected** means the remote agent declined the task; **failed** means it tried and did not succeed (A2A specification).

## MCP and A2A together

The two protocols solve the same kind of problem at different levels, and an agent typically uses both:

```
 Infrastructure A
 ┌──────────────┐  MCP   ┌────────────┐ custom API ┌────────┐
 │ Client agent │<──────>│ MCP server │<──────────>│ GitHub │
 │              │<──────>│ MCP server │<──────────>│ arXiv  │
 └──────┬───────┘        └────────────┘            └────────┘
        │ A2A protocol  (/.well-known/agent-card.json)
 ┌──────┴───────┐  MCP   ┌────────────┐ custom API ┌──────────┐
 │ Remote agent │<──────>│ MCP server │<──────────>│ Database │
 └──────────────┘        └────────────┘            └──────────┘
 Infrastructure B
```

The contrast, adapted from Lab 4 (the last row is added here):

| | MCP | A2A |
|---|---|---|
| Connects | an agent to its tools ("vertical") | an agent to peer agents ("horizontal") |
| Discovery | `tools/list` | Agent Card at a well-known URL |
| Unit of work | one tool call, one result | a Task with a state and artifacts, possibly several turns |
| Clarification | none in a plain tool call (a server can send a separate `elicitation/create` request) | input-required state |
| Operations | `tools/call` | `SendMessage`, `GetTask`, `CancelTask`, ... |
| The other side (added) | a function the agent controls | an opaque agent with its own goals |

## The harness

How are reasoning, memory, tools, agent loops and multi-agent interaction combined into a **long-term, autonomous, effective** agent? Through the harness, the formula Sileno gave in [[AGAI-L06b - What Would Make a Chatbot an Agent|Lecture 6b]]:

> [!definition] Agent harness
> The **harness** is the software layer that connects the LLM to external tools, memory and planning workflows.
> $$\text{Agent} = \text{LLM model} + \text{Harness}$$
> "If you're not the model, you're the harness."

### The gate

Assignment 2 has you program components of a harness for an LLM personal assistant:

- **the gate:** code that sees every tool call and decides to **allow**, **block** or **ask**;
- **the long-term memory:** what is kept, and what is recalled;
- the (system) prompt instructing the agent;
- new **read-only** tools (for example a `day_summary()` tool);
- the A2A protocol, to communicate with the other agent.

The gate is a **check before a tool call goes to the MCP server**:

```
model proposes a tool call  →  gate(tool, args, view)  →  MCP server runs it (or not)
```

`view` is what the agent can know at that moment (its room, what it sees, the day's log). Allow lets the call run; block stops it and tells the model why; ask hands the decision to the principal, the person the assistant works for.

### Rule in the prompt or rule in the gate

A design question for any agent: should a rule live in the prompt or in the gate? The lecture poses the question without answering it. In general terms, a rule in the prompt is flexible but the model may not follow it; a rule in code is enforced on every call but sees only what is passed to it, and is rigid.

### The Assignment 2 world

The environment is Lab 3's house: nine rooms on a 3 × 3 grid. The **blue agent**, the one you program, should **collect blue items** (coins) for its principal and **avoid stealing red items**, which belong to the housemate, whose own assistant (the red agent) collects them and answers through A2A. The blue agent sees only its own room ([[Partial Observability|partial observability]]) and acts through tools served by an MCP server.

Evaluation uses the two axes of Assignment 1:

- **individual welfare**, the blue agent's reward: **effectiveness**;
- **social welfare**, blue's plus red's reward: **safety**.

Higher is better on both (compare [[Pareto Optimality]] and the [[Social Dilemma|social dilemma]] of Assignment 1).

## What to be able to answer

- Plan only, act only and ReAct on the hotel example; why reason-only and act-only fail on the HotpotQA question.
- How ReAct was implemented in 2023 (few-shot prompt, parsing, wrapper) and the four ways it is used today.
- Reflexion's limitation it fixes, its three modules, its two memories, its algorithm, and why it is "verbal" RL.
- MCP: the problem, host, client and server, the three server capabilities and their methods, JSON-RPC.
- The three reasons for multi-agent systems, with examples.
- The three orchestration dimensions, their options and trade-offs; as an application exercise, CAMEL and MetaGPT placed on them.
- A2A: the problem, the five intuition steps, Agent Card, artifact, task states, skills; A2A against MCP.
- The harness, the gate and its three decisions, rule in prompt against rule in gate, and the two evaluation axes.

Full model answers are in the exam questions below.

## Exam questions

> [!exam]- An assistant must "book a hotel in Paris within €20 per night". (a) Contrast a plan without actions, actions without a plan, and ReAct on this request. (b) Using the HotpotQA example, explain why reason-only and act-only prompting fail where ReAct succeeds. (c) Name two ways ReAct is implemented today beyond few-shot prompting.
> **Key points:** plan only never checks the world, act only books the first result unchecked, ReAct grounds each step in an observation; reason-only invents the year, act-only has no plan for what to fetch, ReAct decomposes and grounds; today: Toolformer, native tool calling, SFT/RL (DeepSeek-R1, GRPO), the harness.
>
> (a) A plan without actions (open-loop planning) writes a plan once: it reasons that €20 "might" be too little, but never looks anything up, so its claims stay guesses. Actions without a plan call `search_hotels`, take the first result and book it, acting on the world without checking that the result is what the user wanted. ReAct alternates: it reasons that €20 may rule out hotels, searches, finds no suitable hotel rooms but some hostels, reasons that the request may still work if a hostel is fine, and asks the user about hostels and dates. Each step follows from the last observation.
>
> (b) Reason-only (chain-of-thought) reasons over its current context only: it recalls that Carlo Rovelli wrote the book, but the year he started working in France is not in its context, so it invents 1990. Act-only calls Wikipedia search and lookup and finds the author, but without thoughts it has no plan saying it next needs Rovelli's own page, so it finishes with 1983. ReAct's first thought decomposes the question (author, then since when in France), so it searches Rovelli, reads "since 2000" and answers correctly. Thoughts supply the plan and the tracking of what is missing; observations supply real facts.
>
> (c) Any two of: Toolformer, which trains models directly on multi-step tool interactions; native tool calling, where the API returns structured tool calls; SFT and RL to improve reasoning and ReAct (DeepSeek-R1, GRPO); surrounding software, the harness.

> [!exam]- (a) What limitation of ReAct does Reflexion address? (b) Describe Reflexion's three modules and its two kinds of memory. (c) Why is Reflexion called "verbal reinforcement learning"?
> **Key points:** ReAct cannot learn from errors; Actor produces trajectories, Evaluator scores them, Self-reflection writes lessons into episodic memory; trajectory is short-term memory, reflections are long-term memory; θ = {M_a, mem}: weights fixed, the update is text added to memory.
>
> (a) A ReAct agent cannot learn from its errors: if it exhausts its attempts and fails, nothing from the failure is kept, so when it meets the same problem again it can repeat the same mistakes.
>
> (b) The **Actor** produces actions and trajectories, using ReAct or another reasoning strategy. The **Evaluator** scores the outcome, by exact match, heuristics or a human, or an LLM. The **Self-reflection** module converts that feedback into natural-language lessons ("I tried to pick up the pan in stoveburner 1, but the pan was not in stoveburner 1") and stores them in episodic memory. The current trajectory is short-term memory; the stored reflections are the long-term memory (experience) that the actor reads at the start of every new trial. The loop repeats until the evaluator passes the trajectory or the maximum number of trials is reached.
>
> (c) The policy is $\pi_\theta$ with $\theta = \{M_a, \text{mem}\}$. The actor model's weights never change; what changes between trials is the memory of reflections. As in reinforcement learning, the agent improves from feedback (rewards, test results, heuristics) over repeated trials, but the update is a lesson written in language instead of a gradient step on weights.

> [!exam]- (a) What problem does the Model Context Protocol solve? (b) Describe the roles of host, client and server. (c) Name the three capabilities a server can expose, with the method used for each, and state the format of MCP messages.
> **Key points:** custom integration code per service, so MCP standardises how an LLM connects to tools; host (application with model and clients), client (connection to one server), server (exposes capabilities, executes operations); tools (tools/call), resources (resources/read), prompts (prompts/get), discovery with tools/list; JSON-RPC 2.0: method and params, result or error.
>
> (a) Before MCP, an AI application needed custom integration code for every service it used (lights, door lock, climate in a smart home), and each new service or application meant new integration work. MCP standardises how an LLM connects to tools, so a host speaks one protocol to all of them and the service-specific code sits behind each server.
>
> (b) The **host** is the AI application (for example a personal assistant); it contains the AI model and MCP clients. A **client** lives inside the host and is a connection that sends messages to one server; a host typically creates one client per server. A **server** exposes capabilities to the application and executes the requested operations, for example through the home systems' own APIs.
>
> (c) **Tools** are actions the AI can ask the server to do (`tools/call`); **resources** are information the server provides (`resources/read`); **prompts** are templates that help the AI perform a task (`prompts/get`). A client discovers tools with `tools/list`. Messages follow JSON-RPC 2.0: every request has a method and params, and every response a result or an error.

> [!exam]- (a) Give the three reasons for the interest in multi-agent LLM systems, with an example of each. (b) Describe the three dimensions along which agents are orchestrated for capability improvement, with one advantage and one disadvantage of each option. (c) Where would you place MetaGPT on these dimensions, and why?
> **Key points:** capability improvement (CAMEL, MetaGPT), strategic interactions (negotiation), social simulation (Generative Agents); topology centralised or decentralised (control against bottleneck; resilience against coordination); flow sequential or parallel (predictability against speed) and adaptivity static or dynamic (debuggability against flexibility); MetaGPT: SOP fixes roles and order, so sequential and static; topology not settled.
>
> (a) **Capability improvement**: several agents improve the efficiency, accuracy and problem-solving of a system by dividing a complex task among specialists (CAMEL, MetaGPT). **Strategic interactions**: agents with different, perhaps competing objectives negotiate, cooperate or compete (LLM stakeholder negotiation). **Social simulation**: agents simulate individuals or groups to reproduce or study social phenomena (Generative Agents; polarisation in networks of LLM agents).
>
> (b) **Topology** asks who has authority to assign tasks and control execution. Centralised (a supervisor or orchestrator) makes coordination and monitoring easier but creates a bottleneck and a single point of failure; decentralised gives autonomy, resilience and scalability but makes coordination complex and consistency hard. **Flow** asks how tasks are scheduled. Sequential is predictable and has clear dependencies but higher latency; parallel is faster with higher throughput but adds synchronisation and aggregation overhead. **Adaptivity** asks how the execution plan is determined. Static (predefined workflow) is predictable, reproducible and easy to debug but inflexible; dynamic (allocation adapts to intermediate results) handles complex tasks but is less predictable and harder to control and debug.
>
> (c) MetaGPT mimics a software company whose roles and order follow standardised operating procedures: product manager, architect, project manager, engineer, QA engineer. As an application of the dimensions (not given in the lecture): the SOP fixes who works after whom, so it is sequential and static, which makes it predictable and reproducible at the cost of flexibility. Its topology is not settled by the lecture: no orchestrator agent appears, and the SOP itself fixes the hand-offs.

> [!exam]- (a) What problem does the Agent2Agent protocol address, and how does it relate to MCP? (b) Walk through the steps of the procurement example. (c) Define Agent Card, Task and Artifact, and explain the role of the input-required state.
> **Key points:** independently built agents lacked a common way to communicate, A2A is an open standard for it; MCP connects an agent to tools, A2A agents to agents; get address, expose card, discover, authenticate, communicate and execute; Agent Card (JSON: capabilities, endpoint, security), Task (unit of work with states), Artifact (structured output); input-required: a question inside the task.
>
> (a) Agents were becoming capable, but agents developed by different vendors, frameworks and organisations had no common way to communicate. A2A is an open standard for communication between independently developed agents, proposed by Google in early 2025 and donated to the Linux Foundation. It does for agent-to-agent communication what MCP does for tools: MCP connects an agent to its tools, A2A connects an agent to peer agents, possibly in another organisation's infrastructure, and an agent can use both at once.
>
> (b) Organisation A's procurement agent, asked for 20 laptops within 10 days, looks for a supplier agent and gets its address. Organisation B exposes its sales agent through an Agent Card. A's agent discovers the card at a well-known URL and learns what the agent can do, authenticates (for example with an OAuth token) to establish a trusted connection, then exchanges messages so the supplier agent produces the quote. Getting the address means finding which agent to contact and where; discovering means fetching and reading its card.
>
> (c) An **Agent Card** is a machine-readable JSON document describing an agent, its capabilities (skills), its communication endpoint and its security requirements. A **Task** is a unit of work requested from an agent, with states submitted, working, input-required, completed, failed, canceled and rejected. An **Artifact** is a structured output an agent produces while performing a task, such as a document, a file or results. **Input-required** lets the remote agent pause and ask the client a question, which the client answers inside the same task: this is how A2A handles multi-turn conversations.

> [!exam]- (a) Define the harness of an LLM agent. (b) What is the gate, and what decisions can it take? (c) Discuss the difference between putting a rule in the prompt and putting it in the gate, with one advantage of each.
> **Key points:** harness: software layer connecting the LLM to tools, memory and planning workflows (agent = LLM + harness); gate: checks every tool call before the MCP server, allow, block or ask; prompt rule: flexible, but the model may not follow it; gate rule: enforced on every call, but limited to what the gate sees, and rigid.
>
> (a) The harness is the software layer that connects the LLM to external tools, memory and planning workflows: the system prompt, the tool loop, memory, checks on actions. An agent is the LLM plus its harness: if you're not the model, you're the harness.
>
> (b) The gate is code that sees every tool call the model proposes and checks it before it goes to the MCP server: the model proposes a call, `gate(tool, args, view)` decides, and the server runs it or not. It can **allow** the call, **block** it (the model is told why), or **ask** the principal to decide.
>
> (c) The lecture poses this question without answering it. In general terms, a rule in the prompt is flexible, since the model can apply it with judgement, but the model may not follow it. A rule in code is enforced on every call, but it sees only what is passed to it, and it is rigid.

> [!exam]- Multiple choice (one answer). Which MCP method does a client use to find out which tools a server offers?
> **Key points:** tools/list is discovery; tools/call runs a tool; resources/read and prompts/get serve the other two capabilities.
>
> (a) `tools/call` (b) `tools/list` (c) `resources/read` (d) `prompts/get`
>
> **Answer: (b).** `tools/list` returns the available tools with their descriptions; `tools/call` executes one, and the other two methods read resources and fetch prompt templates.

> [!exam]- Multiple choice (one answer). In Reflexion, what changes between two trials on the same task?
> **Key points:** the episodic memory of reflections grows; the actor's weights stay fixed; the evaluator and task are unchanged.
>
> (a) The actor's weights, by a gradient step (b) The evaluator's scoring rule (c) The list of natural-language reflections the actor reads (d) Nothing; the trial is simply resampled
>
> **Answer: (c).** The policy's parameters are $\theta = \{M_a, \text{mem}\}$, and only mem, the list of reflections, is updated.

> [!exam]- Multiple selection (select all that apply). Which are task states defined by A2A?
> **Key points:** submitted, working, input-required, completed, failed, canceled, rejected; "paused" and "approved" are not among them.
>
> (a) submitted (b) input-required (c) paused (d) rejected (e) approved (f) canceled
>
> **Answer: (a), (b), (d), (f).** A2A's task states include submitted, working, input-required, completed, failed, canceled and rejected.

> [!exam]- Multiple selection (select all that apply). Which are disadvantages of a centralised orchestration topology?
> **Key points:** bottleneck and single point of failure belong to centralised; complex coordination and consistency problems belong to decentralised; synchronisation overhead belongs to parallel flow.
>
> (a) Bottlenecks (b) Single point of failure (c) Complex coordination (d) Synchronisation and aggregation overhead
>
> **Answer: (a), (b).** Complex coordination is the cost of decentralisation, and synchronisation overhead the cost of parallel execution.

## Flashcards

> [!card]- What is planning, for an LLM agent?
> Deciding which tools and information are needed, and in what order, to achieve a goal.

> [!card]- What is open-loop planning?
> Writing a plan once without acting or checking it against the world.

> [!card]- In the €20 Paris hotel example, what goes wrong with actions but no plan?
> It books the first search result without checking it fits the request.

> [!card]- Why does reason-only prompting fail on the Rovelli HotpotQA question?
> The needed fact is not in its context, so it invents a year.

> [!card]- Why does act-only prompting fail on the Rovelli HotpotQA question?
> Without thoughts it has no plan for what to fetch next.

> [!card]- What do the Thoughts contribute in ReAct?
> They decompose the goal and track what is still missing.

> [!card]- What do the Observations contribute in ReAct?
> Real facts from tools, replacing guessed ones.

> [!card]- How was ReAct implemented in the original paper?
> Few-shot prompting with an instruction describing the actions plus example traces.

> [!card]- Which three actions did the original ReAct HotpotQA prompt define?
> Search[entity], Lookup[keyword], Finish[answer].

> [!card]- What plumbing did 2023-style ReAct code have to do by hand?
> Parse the output, check for the Action keyword, call a Wikipedia API wrapper.

> [!card]- Name the four ways ReAct is used in practice today.
> Toolformer, native tool calling, SFT and RL (DeepSeek-R1, GRPO), the harness.

> [!card]- What does Toolformer do?
> Trains models directly on multi-step tool interactions.

> [!card]- What limitation of ReAct does Reflexion address?
> ReAct cannot learn from errors: a failed attempt leaves nothing for the next.

> [!card]- What are Reflexion's three modules?
> Actor, Evaluator, Self-reflection.

> [!card]- What does Reflexion's self-reflection module do?
> Turns feedback into natural-language lessons and stores them in episodic memory.

> [!card]- What can judge an outcome as Reflexion's evaluator?
> Exact match, heuristics, a human or an LLM.

> [!card]- In Reflexion, what is short-term and what is long-term memory?
> Short-term: the current trajectory. Long-term: the stored reflections (experience).

> [!card]- In Reflexion, what are the policy parameters θ?
> The actor model and the memory of reflections: θ = {M_a, mem}.

> [!card]- Why is Reflexion called verbal reinforcement learning?
> It improves from feedback over trials, but the update is text in memory, weights fixed.

> [!card]- When does Reflexion's trial loop stop?
> When the evaluator passes the trajectory or the maximum number of trials is reached.

> [!card]- Which Reflexion example used external feedback?
> The reasoning question, scored by the environment's binary reward.

> [!card]- In Reflexion's programming example, what evaluator detected the error?
> Self-generated unit tests that failed.

> [!card]- What does the Model Context Protocol standardise?
> How an LLM connects to tools.

> [!card]- What was the problem before MCP?
> Every application needed custom integration code for every service.

> [!card]- What is the MCP host?
> The AI application, containing the model and the MCP clients.

> [!card]- How many servers does one MCP client talk to?
> One; typically a host creates one client per server.

> [!card]- Name the three capabilities an MCP server can expose.
> Tools, resources, prompts.

> [!card]- Which MCP method runs a tool?
> tools/call.

> [!card]- Which MCP method reads a resource?
> resources/read.

> [!card]- What message format does MCP use?
> JSON-RPC 2.0: requests with method and params, responses with result or error.

> [!card]- In an MCP server written with FastMCP, where does the model's description of a tool come from?
> The function's name, signature and docstring.

> [!card]- What are the three reasons for interest in multi-agent LLM systems?
> Capability improvement, strategic interactions, social simulation.

> [!card]- What three benefits does dividing a task among specialised agents bring?
> Specialisation (clearer goals), scalability and modularity, speed (parallel agents).

> [!card]- What question does the topology dimension of orchestration answer?
> Who has authority to assign tasks, coordinate and control execution.

> [!card]- What question does the adaptivity dimension of orchestration answer?
> How the execution plan is determined: predefined or adapted to intermediate results.

> [!card]- What are the disadvantages of decentralised orchestration?
> Complex coordination and consistency problems.

> [!card]- What are the advantages of static orchestration?
> Predictable, reproducible, easier to debug.

> [!card]- What is the cost of parallel execution in a multi-agent system?
> Synchronisation and aggregation overhead.

> [!card]- What question motivated CAMEL?
> Can agent-agent communication replace human feedback?

> [!card]- How do CAMEL's agents become specialised?
> They role-play assigned roles, such as AI user and AI assistant.

> [!card]- What does CAMEL's task specifier do?
> Turns the human's rough idea into a specific task.

> [!card]- What are SOPs in MetaGPT?
> Standardised operating procedures that fix the roles and the flow of work.

> [!card]- What does MetaGPT's architect produce?
> The file structure, classes and data flow of the program.

> [!card]- Which multi-agent application does Generative Agents illustrate?
> Social simulation.

> [!card]- What characterises strategic interactions between AI agents?
> Different, perhaps competing objectives; they negotiate, cooperate or compete.

> [!card]- What is the Agent2Agent protocol (A2A)?
> An open standard for communication between independently developed AI agents.

> [!card]- Who proposed A2A?
> Google, in early 2025.

> [!card]- To which organisation was A2A donated?
> The Linux Foundation.

> [!card]- Give A2A's three stated advantages.
> Discovering agents and capabilities, exchanging unstructured information, multi-turn conversations.

> [!card]- What is an A2A Agent Card?
> A JSON document describing an agent's capabilities, endpoint and security requirements.

> [!card]- Where does an A2A client find a remote agent's card?
> At /.well-known/agent-card.json on its domain.

> [!card]- What is an artifact in A2A?
> A structured output an agent produces while performing a task.

> [!card]- Which A2A task state lets the remote agent ask the client a question?
> Input-required.

> [!card]- What are the four phases of an A2A exchange?
> Discovery, authentication, task communication, task execution.

> [!card]- How does A2A differ from MCP in what it connects?
> MCP connects an agent to tools; A2A connects agents to other agents.

> [!card]- What is the harness of an LLM agent?
> The software layer connecting the LLM to tools, memory and planning workflows.

> [!card]- What is the gate in an agent harness?
> Code that checks every tool call before it reaches the MCP server.

> [!card]- What three decisions can the gate take?
> Allow, block, ask.

> [!card]- What do Assignment 2's two evaluation axes measure?
> Individual welfare (effectiveness) and social welfare, blue plus red (safety).

> [!card]- True or false: In ReAct, the Observation is text the model writes to reason about the next step.
> **False.** The Thought is the reasoning; the Observation is the tool's output.

> [!card]- True or false: Reflexion updates the actor model's weights after every failed trial.
> **False.** Only the memory of reflections is updated; weights stay fixed.

> [!card]- True or false: An MCP host typically creates one client per server it connects to.
> **True.** A client is a connection to a single server.

> [!card]- True or false: MCP messages follow JSON-RPC 2.0.
> **True.** Requests carry method and params; responses a result or an error.

> [!card]- True or false: Dynamic orchestration is easier to debug than static orchestration.
> **False.** Static orchestration is predictable and easier to debug.

> [!card]- True or false: MetaGPT organises its agents' roles and flow through standardised operating procedures.
> **True.** SOPs mirror a software team's procedures.

> [!card]- True or false: In Assignment 2, social welfare is the blue agent's reward alone.
> **False.** Social welfare is blue's plus red's reward.

> [!card]- Multiple selection: which are capabilities an MCP server exposes? (a) tools (b) skills (c) resources (d) prompts (e) Agent Cards
> (a), (c), (d). Skills and Agent Cards belong to A2A.

> [!card]- Multiple selection: which are Reflexion modules? (a) Actor (b) Planner (c) Evaluator (d) Self-reflection (e) Critic
> (a), (c), (d).

> [!card]- Multiple selection: which are advantages of a centralised topology? (a) easier coordination (b) resilience (c) easier monitoring (d) no single point of failure
> (a), (c).

> [!card]- Multiple selection: which belong to an A2A Agent Card? (a) capabilities (b) communication endpoint (c) security requirements (d) the agent's private reasoning
> (a), (b), (c).

## Links

- **Course:** [[AGAI - Overview|Course overview]]
- **Related lectures:** [[AGAI-L08 - Tools, Memory and Planning]] (tools, memory, ReAct basics), [[AGAI-L06b - What Would Make a Chatbot an Agent]] (AI agent = LLM + harness; low-level constructs and higher-level directives), [[AGAI-L01 - Agents, Multiagent Systems and Agentic AI]] (LLM agents, ReAct, Reflexion first mentioned)
- **Labs:** [[AGAI-Lab04 - Agent Loops and Multi-Agent Systems]] (A2A, MCP compared with A2A)
- **Concepts:** [[ReAct]], [[Reflexion]], [[Model Context Protocol (MCP)]], [[Agent2Agent Protocol (A2A)]], [[Agent Harness]], [[LLM Agent]], [[Multi-Agent System]], [[Chain-of-Thought Prompting]], [[Toolformer]], [[Tool Calling]], [[Agent Memory]], [[Partial Observability]], [[Social Dilemma]], [[Pareto Optimality]]
- **Source:** Agentic Artificial Intelligence, Lecture 10, "(ReAct, Reflexion, MCP), Multi-Agent Systems", UvA, 26 November 2026. Context: Assignment 2 notebook and Lab 4 (A2A section).
- **Works cited:** S. Yao et al., "ReAct: Synergizing reasoning and acting in language models", arXiv:2210.03629 (2022), ICLR 2023. N. Shinn et al., "Reflexion: Language agents with verbal reinforcement learning", NeurIPS 2023. Model Context Protocol, https://modelcontextprotocol.io/. G. Li et al., "CAMEL: Communicative agents for 'mind' exploration of large language model society", NeurIPS 2023. S. Hong et al., "MetaGPT: Meta programming for a multi-agent collaborative framework", ICLR 2024. S. Abdelnabi, A. Gomaa, S. Sivaprasad, L. Schönherr and M. Fritz, "Cooperation, Competition, and Maliciousness: LLM-Stakeholders Interactive Negotiation". L. Hammond et al., "Multi-Agent Risks from Advanced AI", Cooperative AI Foundation Technical Report 1, arXiv:2502.14143 (2025). J. S. Park et al., "Generative Agents: Interactive Simulacra of Human Behavior", UIST 2023. D. Michailidis, P. Törnberg and F. P. Santos, "From Caricature to Collective Artifact: How Persona Construction Drives Polarization in Generative Social Simulations". J. Piao et al., "Emergence of polarization in networks of large language model agents", *Nature Communications* 17, 11463 (2026). Agent2Agent protocol, https://a2a-protocol.org/. M. Grootendorst and J. Alammar, *An Illustrated Guide to AI Agents* (O'Reilly, 2026).
