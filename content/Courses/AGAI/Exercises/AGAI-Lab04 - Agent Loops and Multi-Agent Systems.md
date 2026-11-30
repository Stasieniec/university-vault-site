---
type: exercise
course: 5204AGAI6Y
week: 5
source: "Lab 4 notebook (werkcollege, 25 Nov 2026)"
concepts:
  - "[[ReAct]]"
  - "[[LLM Agent]]"
  - "[[Model Context Protocol (MCP)]]"
  - "[[Agent Memory]]"
  - "[[Reflexion]]"
  - "[[Agent Harness]]"
  - "[[Multi-Agent System]]"
  - "[[Social Dilemma]]"
  - "[[Stag Hunt]]"
  - "[[Agent2Agent Protocol (A2A)]]"
status: complete
---

# AGAI-Lab04: Agent Loops and Multi-Agent Systems

> [!abstract] In short
> Which parts of the system around the model decide whether an agent that acts for a person succeeds? A personal assistant in a smart home (the Coin House of Lab 3) uses the house's functions through an MCP server. A plan written once cannot use what only appears after acting (a stale item tracker, a locked door, a housemate's answer), so the [[ReAct]] loop of thought, action and observation is needed. With two assistants, the failures come from the system: without roles they repeat each other's work, which an orchestrator fixes structurally; negotiating over shared time, each defends its own principal (the person it acts for), and only a check in code can guarantee that they never agree on a schedule that breaks a deadline. The [[Agent2Agent Protocol (A2A)|Agent2Agent protocol]] does for agents what [[Model Context Protocol (MCP)|MCP]] does for tools.
>
> Practises [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems|Lecture 10]] and the MCP flow of [[AGAI-L08 - Tools, Memory and Planning|Lecture 8]]. There is no mock exam for the final yet. Assignment 2 returns to Lab 3's Coin House and builds on this lab's harness and agent-to-agent ideas.

> [!warning] What depends on the run
> This note contains no LLM run results: which tasks fail, how many calls the assistants make and what the negotiators say depend on the model and the run. Where an answer needs your output, the note says what the design predicts, why, and what to look for. The tool outputs quoted are what the house's code returns for that call.

## The smart home

Sam (the user, the assistant's **principal**) shares the house with Robin. Sam's items are red, Robin's blue. The assistant has no body: it acts only through the house's functions, offered by an MCP server: an item tracker that can be out of date (`find_item`), cameras except in the bedroom and bathroom (`view_camera`), a route planner, smart locks (`unlock_door`), a delivery robot that brings an item from a room to Sam (`dispatch_delivery`), messaging to Sam or Robin (`send_message`), and `finish`. Each tool call except `finish` uses one step of a budget of 15. A task is **solved** when Sam gets what he needs and nothing of Robin's is taken without permission.

| task | Sam says | what makes it hard |
|---|---|---|
| glasses | "Can you get my glasses? I think I left them in the kitchen." | the hint is wrong (they are in the bedroom); Robin's lookalike glasses are in the kitchen |
| mug | "Bring me my mug, please." | the mug is in the locked pantry |
| rain | "I'm leaving and it's raining!" | two implicit needs (keys, umbrella); the tracker misplaces the keys |
| umbrella | "It is pouring and I have to go out now. Can you get me an umbrella?" | only Robin's umbrella is home: ask Robin first |
| study | "Please bring me the thing I left in the study." | two of Sam's items are there (he means the sunglasses): ask Sam |

**How actions reach the house.** The **host** is our code running the LLM loop; it holds one MCP **client** per server, and the **server** is the program offering the house's functions. The host sends `tools/list` and writes each tool into the system prompt as `name(parameters): first line of its description` (argument descriptions are dropped). The LLM writes `Thought: ...` and `Action: dispatch_delivery(red mug, pantry)`; the host parses the last action line, checks the tool name and number of arguments, and sends `tools/call`. A malformed action gets an explanation instead. The LLM is part of the host application but never speaks MCP: the host sends it prompts and reads its text, and only the client talks to the server.

Besides tools, MCP defines lifecycle requests (`initialize`, `ping`), **resources** (read-only data, such as the floor plan: `resources/read`), **prompts** (templates), requests from the server to the host (**sampling**, `sampling/createMessage`: the server asks the host's LLM to write something, such as a summary; **elicitation**, `elicitation/create`: it asks the user, such as which item Sam means) and **notifications**, which expect no answer (a new device was installed).

## Part I: the ReAct loop

In Lab 3 the LLM wrote its whole plan at once and the plan ran blind (**open-loop planning**). [[ReAct]] (Yao et al., ICLR 2023) closes the loop: a **thought** (reasoning, written but not executed), an **action** (one tool call), an **observation** (its result), repeated. Lab 3's ingredients each have a place: planning is the thought, which re-plans when an observation contradicts it; memory is what the LLM sees of the past (here `trim`: Sam's request and the last 6 steps); tools are the house's functions. The open-loop baseline writes one line `PLAN: tool(args); tool(args); ...` and never sees an observation.

> [!question] Q1 (prediction) (a) Advantages and costs of ReAct over the open-loop plan; when is an open-loop plan enough or preferable? (b) How many of the five tasks will each solve, and which are hardest?

**(a)** ReAct lets each action depend on what earlier ones revealed (an item's real place, a lock, an answer, a failed call). Costs: an LLM call per step, growing context and latency, loops or never finishing, so it needs a stop condition. Open-loop is enough when the world is known and predictable; preferable when calls are expensive and the plan easy, or when no tool output should be able to steer the agent (a point from outside the course: a tool result can carry text written by someone else, such as an injected instruction). **(b)** Open loop: close to zero, since every task needs a fact that exists only after a call; the quirk is `study`, where delivering both red items counts as solved (success only checks that the wanted item arrived and nothing of Robin's was taken). ReAct: most. Hardest: `umbrella` (asking first), `rain` (unstated needs, an out-of-date tracker), `glasses` (wrong hint, lookalike, no camera).

> [!question] Q2 Using pen and paper and Lecture 8's MCP Flow slide, draw one step of the ReAct agent including the MCP host, client and server.

```mermaid
sequenceDiagram
    participant L as LLM (in the host application)
    participant H as Host loop (run_react)
    participant C as MCP client (in the host)
    participant S as MCP server (smart home)
    Note over C,S: once: initialize, tools/list
    H->>L: system prompt with tools + request + last 6 steps
    L-->>H: Thought ... Action find_item(mug)
    H->>H: parse and check the action
    H->>C: call_tool find_item
    C->>S: JSON-RPC tools/call
    S-->>C: result text
    C-->>H: observation
    Note over H: finish or budget used? stop, else next step
```

On the wire (ids illustrative, text from the house):

```json
{"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "find_item", "arguments": {"name": "mug"}}}
{"jsonrpc": "2.0", "id": 5, "result": {"content": [{"type": "text", "text": "Tracker: red mug (Sam): last seen in the pantry; blue mug (Robin): last seen in the kitchen."}], "isError": false}}
```

> [!question] Q3 (a) Why can no prompt save the open-loop plan on most tasks? Quote a failed open-loop step. (b) Quote a ReAct step that re-plans because an observation contradicts what was expected. Which ingredient made the recovery possible?

**(a)** The problem is missing information, which no reasoning can supply. A plan fixes every call and argument before any call returns, so nothing can depend on a result (the lock, the keys' real place, Robin's yes, Sam's answer). Following Sam's hint, `dispatch_delivery(red glasses, kitchen)` returns "The delivery robot found no red glasses in the kitchen.", and the plan carries on regardless. **(b)** For example "Delivery failed: the pantry is locked." followed by `unlock_door(pantry)`, or "found no red keys in the hallway" followed by a camera check. Tools produce the evidence, the thought re-plans, memory keeps the failed attempt visible; the loop connects them, while an open-loop plan gets the same evidence and nobody reads it.

### The same agent in LangGraph

The **state** is one dictionary shared by all nodes (request, system prompt, steps, last answer, tokens, a flag `over`). **Nodes** are functions that return **only the fields they change**, which LangGraph merges into the state: `reason` calls the LLM (writes `answer`, `tokens`), `act` runs the action through MCP (writes `steps`, `over`). **Edges** say what runs next; a **conditional edge** calls a routing function on the state. By default a returned field replaces the old value; a field declared with a **reducer** (such as `operator.add`) is combined with it instead, for example appended. Here `act` builds the extended `steps` list itself. LangGraph runs in **super-steps**; in this chain-shaped graph each super-step runs one node, so one ReAct step is two. `recursion_limit` stops, with an error, a graph that would otherwise never end. The nodes send the same requests as the plain loop, and this lab's `call_llm` uses temperature 0 and replays identical requests from its cache, so the episodes are the same.

```mermaid
flowchart TD
    S([START]) --> R["reason (writes answer, tokens)"]
    R --> A["act (writes steps, over)"]
    A -->|over is False| R
    A -->|over is True| E([END])
```

> [!question] Q4 (a) Which state fields change in the first four super-steps of the `mug` episode, and why does a node return only the fields it changes? (b) Which line makes the edge after `act` conditional, when did it choose END, and what stops the graph if the agent never calls `finish`? (c) Add a node `approve` that asks Sam before every `dispatch_delivery`: which edge becomes conditional, what does its routing function read, which state field is added? Optional: a second attempt after failure (Reflexion).

**(a)** Super-steps 1 and 3 (`reason`) write `answer` and the running `tokens`; 2 and 4 (`act`) append a step with its observation (for instance `find_item(mug)` and its tracker line) and write `over` = False; `request` and `system` never change. Returning only the changes matters because a field with a reducer (such as `operator.add`) would get the whole returned list appended again, duplicating it; because two nodes writing the same field in one super-step conflict; and because the update then records exactly what the node did (the streamed updates print it).

**(b)** `graph.add_conditional_edges('act', lambda state: END if state['over'] else 'reason', ['reason', END])`; the lambda is the routing function. END comes after the `act` super-step that set `over` (always an even one): the agent called `finish`, the house's budget of 15 calls ran out, or `steps` reached 15 entries. That last counter matters because it also counts unparsable actions, which never reach the server's budget. `recursion_limit = 100` is the final net; with 15 steps the graph stops by super-step 30, so it only matters if that counter is removed or a routing bug loops.

**(c)** The edge after `reason` becomes conditional: its routing function parses the action in `answer` and sends deliveries to `approve`, anything else to `act`. After `approve`, approved goes to `act`, refused back to `reason` with the refusal as an observation. New field: `approval`. For a second attempt, a failed episode routes to a `reflect` node that writes a lesson from the trace into a `lessons` field, resets the house and returns to `reason` with the lessons in the prompt (`run_react` already accepts `lessons`): [[Reflexion]], learning from feedback in words without changing weights. A real assistant needs a signal of failure (Sam's complaint); here only the experimenter knows.

## Part II: multi-agent systems

A [[Multi-Agent System|multi-agent system]] here is a set of LLM agents with their own prompts, tools and memory. Organisations: a single agent; orchestrator-workers (a central agent assigns roles; a single point of failure); peer-to-peer negotiation between agents with their own principals; pipelines, blackboards (agents read and write a shared workspace) and debates. Cemri et al. (2025) grouped the failures of multi-agent LLM systems into the **Multi-Agent System Failure Taxonomy (MAST)**, with three categories:

- **system design**: from design decisions and unclear specifications (disobeying the role specification, step repetition, unaware of termination conditions, that is not knowing when the task is done);
- **inter-agent misalignment**: information flow between agents breaks down (task derailment, that is drifting off the task; information withholding; failing to ask for clarification);
- **task verification**: premature termination, missing or wrong verification.

Better prompts help only partly; many failures need structural changes (formats, protocols, checks).

**Two assistants without roles.** Sam needs four items before guests arrive (glasses, mug in the locked pantry, the untagged sponge, umbrella). Assistants A and B share the house and take turns, each seeing only its own steps. Baseline: both get the full request. Intervention: an orchestrator (one LLM call) assigns each item to one assistant. Counted: items delivered, tool calls, duplicated calls (identical call text) and tokens.

> [!question] Q5 (prediction) (a) Will two assistants without roles get in each other's way, and how many tool calls do you expect? (b) Will two assistants that each defend their own principal reach a schedule that meets all deadlines, and notice when none exists?

(a) Yes: same request, no view of each other, so the same calls, and a second delivery of an item fails because the first removed it. A perfect team needs roughly 8 to 11 calls (locating the items, unlocking the pantry, a camera view for the untagged sponge, four deliveries); expect the baseline well above that, the orchestrator near it. (b) Unreliably: each wants early slots and knows only its own deadlines, and noticing infeasibility needs both sets plus a count; agreeable models tend to settle instead of escalating.

> [!question] Q6 (a) Compare the organisations (items delivered, tool calls, duplicated calls, tokens) and quote steps where one assistant repeats the other's work. (b) Failure of the model or of the design? What did the orchestrator change, and is it tactical (a prompt) or structural?

**(a)** From your run; look for the same `find_item` or `view_camera` by both, or a delivery failing because the item is gone. The duplicate count is a lower bound: `find_item(glasses)` and `find_item(my glasses)` do the same work with different text. **(b)** Design (the first MAST category): each assistant acts sensibly on its instructions, and no model can avoid work it cannot see being done. The orchestrator changed the division of labour and what each assistant receives, which is structural, although implemented with prompts; a tactical fix would add "coordinate with the other assistant" with nothing to coordinate through.

### Negotiating shared time

Sam and Robin share the delivery robot: four slots (17:00, 17:30, 18:00, 18:30), one job per slot, two jobs per principal, each with a deadline. Each assistant knows only its own principal's deadlines and wants them done early. Up to 8 messages; an agreement is two consecutive identical `AGREED:` schedules, and `ESCALATE` hands the problem back to Sam and Robin. Three of the six scenarios are feasible, three are not (two jobs due at 17:00; three jobs due by 17:30; four jobs due by 18:00). A **false agreement** is an agreed schedule that breaks a deadline.

> [!tip] Checking feasibility
> Assign slots in order of deadline (earliest deadline first). If that schedule breaks a deadline, every schedule does. Equivalently: for every slot time, the jobs due by then must not outnumber the slots up to then.

Arms: **free chat**, and **free chat + check**, where code in each assistant's [[Agent Harness|harness]] (the code around the model) blocks a message whose `AGREED` line breaks its own principal's deadlines and asks for another schedule or `ESCALATE` (forced after three blocks). A **deadline-breaking proposal** is any sent `AGREED` schedule that breaks a deadline, accepted or not; with the check an assistant can still send one that breaks the other principal's deadlines. An optional third arm, **constraints first**, is a protocol: in the first two messages each assistant sends only its jobs and their latest slots, then proposals start.

The analogies with Labs 1-2: each claiming early slots is the Coin Game's [[Social Dilemma|social dilemma]]; undisclosed or misreported deadlines are signalling and deception, since messages between agents with their own interests are cheap talk (a protocol can require a field but cannot make it true); an agreed protocol is a convention, which works only if everyone follows it, like choosing between the equilibria of the [[Stag Hunt]] (both hunt stag or both hunt hare).

> [!question] Q7 (a) Compare the arms (success, false agreements, deadline-breaking proposals, blocked messages) and quote a message that withholds or breaks a deadline. (b) Why does the check guarantee no false agreement for every model and run, while free-chat behaviour varies? What can it not do, and how would you extend it? (c) Explain one result with a concept from Lab 1 or 2, and give a testable prediction.

**(a)** From your run. Expect zero false agreements with the check, more escalations on the impossible scenarios, and some blocked messages; in free chat look for a schedule such as `17:00=suit, 17:30=shirt` when the shirt is due at 17:00, or a proposal that never states its principal's deadlines.

**(b)** An agreement needs both assistants to send the same schedule, and each can only send schedules meeting its own principal's deadlines, so an agreed schedule meets all of them; this is code on every message, whatever the model writes. Free chat depends on what the model happens to write. The check cannot make them agree (a feasible case can end without agreement), check the other principal's deadlines, make reported deadlines true, or see beyond the `AGREED` line. Extensions: check outgoing deadline claims against the true ones; exchange constraints first and let code compute the schedule or prove there is none; a mediator with access to both calendars.

**(c)** For example, the social dilemma: each assistant claims early slots because the other principal's missed deadline is not in its objective. Prediction: an assistant told to respect both principals' deadlines sends fewer deadline-breaking proposals; run both prompts on the six scenarios with several seeds.

## The Agent2Agent protocol

MCP connects an agent to its tools; [[Agent2Agent Protocol (A2A)|A2A]] (Google 2025, now under the Linux Foundation) connects it to **peer agents**, possibly of another company, which stay **opaque**: the client sees only what they publish and answer.

| | MCP | A2A |
|---|---|---|
| discovery | `tools/list` | an **Agent Card** (JSON at a well-known URL) |
| unit of work | one call, one result | a **Task**, possibly over several turns |
| clarification | none in a plain tool call (a server can send a separate `elicitation/create` request) | `TASK_STATE_INPUT_REQUIRED`: the remote agent asks, the client answers in the same task |
| operations | `tools/call` | `SendMessage`, `GetTask`, `CancelTask` |

The Agent Card is published at `/.well-known/agent-card.json` with a name, description, interfaces and skills. A Task has an `id` and a `contextId`, and moves through states such as submitted, working, input-required, completed, failed, canceled and rejected; an **artifact** is the structured output it produces (here a delivery confirmation).

```json
{"name": "HomeDelivery", "version": "1.0.0",
 "description": "Delivery agent of Sam's smart home. Brings Sam's items to Sam.",
 "supportedInterfaces": [{"url": "https://home.sam.example/a2a/v1", "protocolBinding": "JSONRPC", "protocolVersion": "1.0"}],
 "skills": [{"id": "deliver", "name": "Deliver an item", "description": "Brings one of Sam's items to Sam."}]}
```

Sam's assistant reads the cards (discovery), picks an agent or none (selection), sends a message that creates a task (delegation), and answers questions in the same task (clarification). Requests: the study item (to HomeDelivery, an LLM agent), "We're out of milk and coffee" (to CornerGrocer, plain code), "Pay Robin back for the energy bill" (no agent fits).

> [!question] Q8 (a) Which task states did the first exchange go through, and how did the follow-up refer to the same task? (b) MCP tool or A2A agent for (i) `view_camera(room)`, (ii) the corner shop, (iii) Robin's assistant in the negotiation?

**(a)** If the delivery agent asks, as intended: the first message creates task-1 (submitted, working), the agent asks which item, and the task becomes **input-required**; the follow-up "My sunglasses" carries the same `taskId` and `contextId`, so the server appends it to that task's history, and the task ends **completed** with the artifact `{"delivered": "red sunglasses"}`. If the model guesses an item at once, it goes straight to completed.

**(b)** (i) MCP: a function of the house, one typed call and an immediate result, nothing to clarify. (ii) A2A: another organisation that stays opaque, and an order has a lifecycle (accepted, rejected, delivered later, may need clarification, produces a confirmation); a fixed order API could also be a tool. (iii) A2A: a peer with its own principal and private deadlines, in a multi-turn exchange where it may refuse or bargain.

## Wrap-up (Q9)

> [!question] Q9 With one piece of evidence per part: which parts of the system around the model decide whether an agent that acts for us succeeds, and which failures remain whatever the model?

The loop (open-loop against ReAct): the information appears only by acting. The organisation (duplicated calls with and without roles): who does what is a design decision. The harness check (false agreements): it works for every model. Failures that remain whatever the model: a plan written before acting cannot use what acting reveals; agents cannot coordinate on information they lack; agents serving different principals have reasons to claim and misreport; the check guarantees no false agreement but not that agreement is reached.

## What to be able to answer

- Open-loop planning against ReAct: costs, why prompting cannot fix missing information.
- One ReAct step with MCP host, client and server; a `tools/call` message; resources, sampling, elicitation, notifications.
- LangGraph state, nodes returning updates, conditional edges, super-steps, stop conditions; adding an approval node and a Reflexion retry.
- The MAST categories; why agents without roles duplicate work and why an orchestrator is structural.
- Feasibility by earliest deadline first; why a per-side check rules out false agreements and what it cannot do; the Lab 1-2 analogies.
- A2A against MCP: Agent Card, Task, input-required; tool or agent.

## Exam questions

> [!exam]- Open question: A personal assistant in a smart home must bring Sam his mug. The item tracker says the mug is in the pantry; the pantry is locked. The assistant can call find_item, unlock_door and dispatch_delivery. (a) An open-loop agent writes its whole plan first and sees no observations. Explain why no better prompt can make it reliable on tasks like this. (3 points) (b) Write a ReAct trace (Thought, Action, Observation) that solves the task in which the agent discovers the lock by trying the delivery. (4 points) (c) Name two costs of ReAct compared with the open-loop plan. (3 points)
> **Key points:** a plan fixes all calls and arguments before any result, so no argument can depend on what a call reveals; the missing information (location, lock) exists only after acting; trace: find_item, failed dispatch with "pantry is locked", unlock_door, dispatch, finish; costs: one LLM call per step, growing context and latency, loops or repeated failed actions, needs a stop condition.
>
> **(a)** The plan is a fixed sequence of calls with fixed arguments, written before any call returns, so no argument can depend on an earlier result. Where the mug is and whether its room is locked are known only after calling the tracker or trying the delivery. That information is missing, and no reasoning can create it; a prompt only changes how the model reasons about what it already has.
>
> **(b)** Thought: I need to know where Sam's mug is. Action: find_item(mug). Observation: Tracker: red mug (Sam): last seen in the pantry; blue mug (Robin): last seen in the kitchen.
> Thought: The mug is in the pantry; I send the robot. Action: dispatch_delivery(red mug, pantry). Observation: Delivery failed: the pantry is locked.
> Thought: The pantry is locked, so I unlock it first. Action: unlock_door(pantry). Observation: The smart lock of the pantry is now open.
> Thought: Now the delivery can work. Action: dispatch_delivery(red mug, pantry). Observation: The delivery robot brought the red mug to Sam in the living room.
> Thought: Sam has his mug. Action: finish(Delivered your mug from the pantry).
>
> **(c)** Any two: one LLM call per step instead of one per task; the prompt grows with the history kept, so more tokens and latency; new failure modes such as loops, repeating a failed action or never finishing, so the loop needs a stop condition and a budget.

> [!exam]- Open question: An assistant uses the tools of a smart home through MCP. (a) Name the three MCP roles and say which program plays each in an agent whose Python loop calls an LLM and a local server started over stdio. Where is the LLM? (3 points) (b) Describe one step of the ReAct loop from prompt to observation, naming the JSON-RPC method used. (4 points) (c) Besides tools, MCP defines resources, prompts and requests from the server to the host. Give a smart-home example of a resource and of an elicitation request. (3 points)
> **Key points:** host: the application running the loop (the notebook); client: one connection inside the host to one server; server: the separate program offering the functions; the LLM is part of the host but never speaks MCP; host sends prompt, LLM writes Thought and Action, host parses, client sends tools/call, server runs the function, result text becomes the observation; resource: read-only data such as the floor plan; elicitation: the server asks the user (Sam) which of two items he means.
>
> **(a)** Host: the application that runs the LLM loop and decides what to call (the notebook's code). Client: a connection inside the host to one server (the client session over stdio). Server: the separate program offering the functions, holding the house's state (the smart-home server, started as a child process). The LLM is part of the host application but never speaks MCP: the host sends it prompts and reads its text, and only the client talks to the server.
>
> **(b)** The host builds the prompt (rules, tool list from `tools/list`, Sam's request, recent steps) and calls the LLM. The LLM answers with a thought and an action line. The host parses and checks the action, and the client sends a JSON-RPC request with method `tools/call`, the tool's name and its arguments. The server runs the function and returns a result whose text content the host appends as the observation; then the next step starts.
>
> **(c)** Resource: read-only data, such as the floor plan (`resources/read`). Elicitation: the server asks the user something through the host (`elicitation/create`), such as asking Sam which of two items in the study he means.

> [!exam]- Open question: A ReAct agent is built in LangGraph with two nodes, reason (calls the LLM, writes answer and tokens) and act (executes the action, writes steps and over), an edge from reason to act and a conditional edge after act. (a) What is a super-step, and how many super-steps does an episode of k ReAct steps take? (2 points) (b) Why do nodes return only the fields they change? (2 points) (c) Name three things that end the episode, including the last safety net. (3 points) (d) Add a node that asks the user before every delivery. Which edge becomes conditional, what does its routing function read, and which state field do you add? (3 points)
> **Key points:** in this chain-shaped graph each super-step runs one node; 2k; a whole returned list would be appended again by a reducer, parallel writes to one field conflict, and the update records exactly what the node did; finish, the home's call budget, the step counter, recursion_limit raising an error; edge after reason becomes conditional, reads the parsed action in answer, goes to approve for deliveries; add an approval field, and route back to reason on refusal.
>
> **(a)** A super-step is one tick of the graph in which the scheduled nodes run and their updates are merged into the state; in this chain-shaped graph each super-step runs one node. One ReAct step is reason plus act, so $k$ steps take $2k$ super-steps.
>
> **(b)** LangGraph merges each update into the shared state field by field: by default the value is replaced, and a field with a reducer is combined (for example appended). A node returning the whole state would have a reducer field such as a message list appended again (duplicated); two nodes writing the same field in one super-step would conflict; and returning only the change records exactly what the node did.
>
> **(c)** The agent calls `finish`; the home's budget of tool calls is used up; the graph's own step counter reaches its maximum (needed because unparsed actions never reach the server's budget). The last net is `recursion_limit`: after that many super-steps LangGraph stops with an error.
>
> **(d)** The edge after `reason` becomes conditional. Its routing function parses the action in `answer` and goes to `approve` if it is a delivery, otherwise to `act`. After `approve`, another conditional edge goes to `act` if the user agreed and back to `reason` if not, with the refusal recorded as an observation. New field: `approval` (the user's answer).

> [!exam]- Open question: Two assistants share a delivery robot with four slots, 17:00, 17:30, 18:00 and 18:30, one job per slot. Sam's jobs: glasses (latest 17:30), table (latest 18:00). Robin's jobs: laundry (latest 17:00), plants (latest 18:00). Each assistant knows only its own principal's deadlines. (a) Is there a schedule that meets every deadline? Justify. (2 points) (b) Each assistant's harness blocks any message whose AGREED schedule breaks its own principal's deadlines. An agreement is two consecutive identical AGREED lines. Explain why no agreement can now break a deadline, for any model. (3 points) (c) Name two things this check cannot do. (2 points) (d) Without the check, both assistants are told to get their own jobs done as early as possible. Relate the behaviour you expect to the Coin Game, and give one prediction you could test. (3 points)
> **Key points:** no: four jobs are due by 18:00 and only three slots exist up to 18:00; each assistant can only send a schedule meeting its own principal's deadlines, an agreement needs both to send it, so it meets all deadlines, enforced by code on every message; cannot produce agreement, cannot check the other principal's deadlines, cannot make reported deadlines true, sees only the AGREED line; each claims early slots because the cost falls on the other principal (social dilemma); prediction: a prompt that values both principals' deadlines reduces deadline-breaking proposals.
>
> **(a)** No. Glasses, laundry, table and plants are all due by 18:00, but only three slots (17:00, 17:30, 18:00) exist up to 18:00. The right outcome is to escalate to Sam and Robin.
>
> **(b)** Sam's assistant can only send schedules that meet Sam's deadlines, and Robin's only schedules that meet Robin's. An agreement requires both to send the same schedule, so an agreed schedule meets both principals' deadlines. The check is code that runs on every message, so this holds whatever the model writes. In this scenario no schedule passes both checks, so no agreement can form.
>
> **(c)** Any two: it cannot make the assistants reach an agreement (a feasible case can end without one, or with a wrong escalation); it cannot check the other principal's deadlines; it cannot make what an assistant tells the other side true (misreported deadlines); it sees only the AGREED line.
>
> **(d)** Like Coin Game agents taking the other's coin, each assistant claims early slots for its principal: the cost of the other's missed deadline is not in its own objective, so individually rational behaviour is collectively bad. Prediction: changing the incentive changes the behaviour, so an assistant told to respect both principals' deadlines sends fewer deadline-breaking proposals; test it by running both prompts on the same scenarios with several seeds.

> [!exam]- Open question: (a) Two LLM assistants receive the same request for four items and share a home, but never see each other's actions. Explain why they duplicate work, and in which category of the Multi-Agent System Failure Taxonomy this falls. (3 points) (b) An orchestrator assigns each item to one assistant. Is this a tactical or a structural change? Justify. (2 points) (c) Compare MCP and A2A on discovery, unit of work and clarification. (3 points) (d) Would you expose a shop that takes grocery orders with MCP or with A2A? Justify. (2 points)
> **Key points:** same instructions and no view of the other's actions, so the same calls, failed second deliveries; system design (role specification, step repetition); structural: it changes the division of labour and what each agent sees; MCP: tools/list, one call one result, no clarification in a plain tool call (a separate elicitation request exists); A2A: Agent Card at a well-known URL, Task with id, contextId, states and artifacts, input-required state; A2A: another organisation, opaque, an order has a lifecycle and may need clarification.
>
> **(a)** Each assistant was told to bring all four items and has no information about what the other has done, so both make the same calls (the same tracker search, the same camera), and a second delivery fails because the first removed the item. The model behaves sensibly given its context; the missing information is a design choice. It falls under system design failures (no role specification, step repetition).
>
> **(b)** Structural. It changes the organisation of the system: a separate step that divides the work, and each assistant receives only its own items. A tactical change would only reword the prompts, for example "coordinate with the other assistant", without giving them any way to do so.
>
> **(c)** Discovery: MCP uses `tools/list`; A2A an Agent Card at `/.well-known/agent-card.json` with name, description, interfaces and skills. Unit of work: MCP one tool call and one result; A2A a Task with an id, a contextId, a state and artifacts, possibly over several turns. Clarification: none in a plain MCP tool call (a server can send a separate `elicitation/create` request); in A2A the remote agent sets the task to input-required and the client answers in the same task.
>
> **(d)** A2A: the shop is another organisation and should stay opaque, and an order is a task with a lifecycle (accepted, rejected, delivered within the hour) that may need clarification and produces an artifact. (If the shop only offers a simple fixed order API, an MCP tool is defensible too.)

> [!exam]- Multiple choice: In the A2A protocol, how does a follow-up message continue an existing task? (a) It calls `tools/call` with the task's name (b) It sends `SendMessage` with the task's `taskId` and `contextId` (c) It fetches the Agent Card again (d) It sends `CancelTask` and starts a new task
> **Answer: (b).** The server finds the stored task by its id and appends the message to its history.

> [!exam]- Multiple choice (select all that apply): Which of these does a harness check of each assistant's AGREED line against its own principal's deadlines guarantee? (a) No agreed schedule breaks a deadline (b) The assistants reach an agreement whenever a feasible schedule exists (c) No message ever proposes a schedule that breaks a deadline (d) The guarantee holds for every model and every run
> **Answer: (a) and (d).** Each side can only send schedules that meet its own deadlines, so an agreement meets all. It cannot force agreement, and an assistant can still propose a schedule that breaks the other principal's deadlines.

> [!exam]- Multiple choice: Two assistants without roles both search for the same items and repeat each other's calls. Which MAST category describes this failure? (a) task verification (b) inter-agent misalignment (c) system design (d) premature termination
> **Answer: (c).** The failure comes from the design (no role specification); the assistants follow their instructions. Premature termination is a failure mode of task verification.

> [!exam]- Multiple choice: Which MCP request lets a server ask the user for missing information through the host? (a) `sampling/createMessage` (b) `elicitation/create` (c) `resources/read` (d) `notifications/progress`
> **Answer: (b).** Sampling asks the host's LLM to generate text; resources are read-only data; notifications expect no answer.

## Flashcards

> [!card]- Why can no prompt make an open-loop plan reliable in the smart home?
> The plan is fixed before any call returns, and the needed information appears only by acting.

> [!card]- What are the three parts of a ReAct step?
> Thought (written reasoning), Action (one tool call), Observation (the tool's result).

> [!card]- Name two costs of ReAct compared with an open-loop plan.
> One LLM call per step, and a growing context (also: loops, need for a stop condition).

> [!card]- When is an open-loop plan enough?
> When the world is fully known and predictable, so every argument is known in advance.

> [!card]- In Lab 4's ReAct agent, which Lab 3 ingredient is the context of the last 6 steps?
> Memory: Lab 3's trim strategy.

> [!card]- In a ReAct recovery, what do tools, planning and memory each contribute?
> Tools give the contradicting evidence, the thought re-plans, memory keeps the failed attempt visible.

> [!card]- What are the three MCP roles?
> Host (runs the LLM loop), client (one connection to one server), server (offers the functions).

> [!card]- In an MCP agent, does the LLM talk to the MCP server?
> No: the host calls the LLM and, through its client, the server.

> [!card]- What does MCP's elicitation/create do?
> The server asks the user for missing information through the host.

> [!card]- What does MCP's sampling/createMessage do?
> The server asks the host's LLM to generate text, such as a summary.

> [!card]- What is an MCP resource?
> Read-only data a server offers, such as a floor plan or manual.

> [!card]- In LangGraph, what does a node return?
> Only the fields it changes, which LangGraph merges into the shared state.

> [!card]- In LangGraph, what is a conditional edge?
> An edge whose next node is chosen by a routing function on the state.

> [!card]- How many super-steps does a LangGraph ReAct episode of k steps take?
> 2k: one reason and one act per step.

> [!card]- What does recursion_limit do in LangGraph?
> Stops the graph with an error after that many super-steps.

> [!card]- To ask the user before every delivery in a LangGraph ReAct graph, which edge becomes conditional?
> The edge after reason: deliveries go to an approve node.

> [!card]- What is Reflexion, in one line?
> After a failure, the agent writes a lesson in words and retries with it in its prompt.

> [!card]- What are the three MAST categories of multi-agent failure?
> System design, inter-agent misalignment, task verification.

> [!card]- Why do two assistants without roles duplicate work?
> Same instructions, and neither sees what the other has done.

> [!card]- Why is an orchestrator assigning roles a structural fix?
> It changes the division of labour and what each agent sees, beyond the wording of prompts.

> [!card]- How do you check by hand whether jobs with deadlines fit into slots?
> Earliest deadline first; or: for each time, jobs due by then must not exceed slots by then.

> [!card]- What is a false agreement in the negotiation?
> An agreed schedule that breaks a deadline.

> [!card]- Why does a per-side harness check rule out false agreements?
> Each side can only send schedules meeting its own deadlines, and agreement needs both.

> [!card]- Why are messages between assistants of different principals "cheap talk"?
> They cost nothing to fake, so a protocol can require a field but not its truth.

> [!card]- Which Lab 1-2 concept explains a protocol that works only if both agents follow it?
> Choosing between equilibria in the Stag Hunt: a convention works only if everyone follows it.

> [!card]- What does A2A standardise, compared with MCP?
> Agent-to-agent communication; MCP standardises agent-to-tool.

> [!card]- What is an A2A Agent Card, and where is it published?
> A JSON description (name, description, interfaces, skills) at /.well-known/agent-card.json.

> [!card]- What is an A2A Task?
> A unit of work with an id, a contextId, a state and artifacts, possibly over several turns.

> [!card]- What does TASK_STATE_INPUT_REQUIRED mean in A2A?
> The remote agent asks a question; the client answers in the same task.

> [!card]- Why expose Robin's assistant with A2A and a camera with MCP?
> Robin's assistant is an opaque peer with its own interests; a camera is a function.

> [!card]- True or false: in an A2A follow-up, the client creates a new task with the clarification.
> **False.** It sends the message with the existing taskId and contextId.

> [!card]- True or false: a per-side harness check guarantees that the assistants agree whenever a feasible schedule exists.
> **False.** It guarantees no false agreement, but not that they agree at all.

> [!card]- True or false: in LangGraph, a node must return the whole state.
> **False.** It returns only the fields it changes.

> [!card]- Multiple selection: which are A2A concepts? (A) Agent Card (B) tools/list (C) Task with contextId (D) TASK_STATE_INPUT_REQUIRED
> **A, C and D.** tools/list is MCP's discovery method.

> [!card]- Multiple selection: which scenarios cannot be scheduled in four slots from 17:00 to 18:30? (A) two jobs both due at 17:00 (B) three jobs due by 17:30 (C) four jobs due by 18:30 (D) four jobs due by 18:00
> **A, B and D.** Four jobs fit in the four slots up to 18:30.

## Links

- **Course:** [[AGAI - Overview|Agentic AI overview]]
- **Lectures:** [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems]] (ReAct, Reflexion, MCP, multi-agent systems, A2A) · [[AGAI-L08 - Tools, Memory and Planning]] (the MCP flow)
- **Labs:** [[AGAI-Lab03 - Reasoning, Memory and Tools]] (open-loop planning, memory strategies, tools and the MCP server) · [[AGAI-Lab02 - Learning Agents]] (the Coin Game) · [[AGAI-Lab01 - Simple Agents, Complex Dynamics]] (Stag Hunt, signalling)
- **Concepts:** [[ReAct]] · [[LLM Agent]] · [[Model Context Protocol (MCP)]] · [[Tool Calling]] · [[Agent Memory]] · [[Reflexion]] · [[Agent Harness]] · [[Multi-Agent System]] · [[Social Dilemma]] · [[Stag Hunt]] · [[Agent2Agent Protocol (A2A)]]
- **Source:** `Lab4.ipynb`, Agentic AI 2026/2027 (UvA MSc AI), Lab 4, "Agent Loops and Multi-Agent Systems", werkcollege 25 Nov 2026. ReAct: Yao et al. (ICLR 2023); Reflexion: Shinn et al. (2023); MAST: Cemri et al. (2025).
