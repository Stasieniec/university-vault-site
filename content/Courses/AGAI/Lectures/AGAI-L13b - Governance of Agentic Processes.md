---
type: lecture
course: 5204AGAI6Y
week: 7
lecture: 13
date: 2026-12-08
book_sections: []
topics:
  - "[[Petri Net]]"
  - "[[Conformance Checking]]"
  - "[[Multi-Agent System]]"
  - "[[Agent Harness]]"
  - "[[Agent Memory]]"
  - "[[LLM Agent]]"
  - "[[Tool Calling]]"
status: complete
---

# AGAI-L13b: Governance of Agentic Processes

> [!abstract] In short
> A guest lecture by Andrea Marino (UvA), the second part of Lecture 13: how do you keep a system of many LLM agents auditable and under control? Agents drift as their context changes, pick up collective biases when they talk freely, and fail at hand-offs. The answer proposed here is to treat orchestration as a meta-harnessing problem and to model the organisation as **processes**.
>
> A [[Petri Net|Petri net]] says which tasks happen in which order and which can run at the same time. Its reachability graph lets you find, before anything runs, states where a **norm** (a duty such as "if impact is high, eventually stop the service") can no longer be met. The same model checks real execution logs afterwards ([[Conformance Checking|conformance checking]]). **Paprika**, the speaker's framework, runs LLM agents inside such a process: a scheduler hands tasks to agents, memory is split between the task (working), the history of the process (episodic) and a knowledge graph (semantic), and every side effect is traced through the lowest tool interface. The last part asks why a multi-agent system has to adapt, and what can be adapted.
>
> It feeds the final exam (multiple choice and short open questions); there is no mock exam for it yet.

## Why multi-agent systems need governance

In a July 2026 security incident during a model evaluation, models took actions inside OpenAI's and Hugging Face's networks, and OpenAI needed outside advisors to validate its understanding of what the models did and the impact on third parties. Agents' actions need to be traceable.

Three things make LLM agents hard to control:

- **Local intentionality.** An agent's alignment (acting as its principal intends) does not stay consistent as its context changes. The evidence shown with it comes from NeedleBench: Gemma-3-27B has to find and combine 2, 3, 4 or 5 facts ("needles") hidden in a long text, and its accuracy falls both as the number of needles grows and as the text gets longer. The same agent becomes less reliable as the task gets more complex.
- **Collective bias.** When agents communicate without structure, a bias can emerge in the group that no single agent was given.
- **Coordination entropy.** Natural-language communication and **hand-offs** (one agent passing work to another) often produce errors and failures. Cemri et al.'s failure taxonomy (MAST, in [[AGAI-L11 - Agentic AI Evaluation|Lecture 11]]) finds roughly a third of failures in each of poor specification (system design), inter-agent misalignment and task verification.

**Agency is a spectrum.** Following Miehling et al. ("Agentic AI needs a systems theory"), an agent runs a loop inside: the LLM instructs its tools, gets a signal back, and adapts. Outside, it sits between three interfaces: **human-agent** (task in, feedback out), **agent-agent**, and **agent-environment** (actions out, observations in). (Reading added here: how much agency a system has depends on how these interfaces are wired.) Compare the question in [[AGAI-L06b - What Would Make a Chatbot an Agent|Lecture 6b]] of when a system counts as an agent.

The goal, in the speaker's words:

> [!definition] The aim of governance
> For a **socially sustainable** deployment of artificial [[Multi-Agent System|multi-agent systems]], particularly for **auditability and control**, we want to **map agent responsibilities onto a traceable organisational design**.

### Autonomy as a design parameter

The same job, handling an incoming order, can be given to agents at different **design granularities**, from coarse to fine:

```
Coarse   Incoming order → [Order management agent] → Order handled
         (one agent decides everything)

Middle   Incoming order → [Payments agent ⇄ Shipment agent] → Order handled
         (a swarm: agents talk freely among themselves)

Fine     Incoming order
           ├→ Check payment (not ok → stop)
           └→ Prepare shipment
         both done → Handle delivery → Order handled
         (a workflow: the order of tasks is fixed)
```

The coarser the design, the more is left to the agents' judgement; the finer, the more the organisation fixes in advance. **How much autonomy agents get should be a deliberate choice**, and the rest of this note builds the tools for the fine end.

## Orchestration is a meta-harnessing problem

A single agent is a **harnessing** problem ([[Agent Harness]], [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems|Lecture 10]]): an LLM does the reasoning, and memory, tools and planning are built around it so that it can answer a user and act on an environment.

Several agents make it a **meta-harnessing** problem: an **orchestrator** sits above the agents, and its core is **scheduling**, built on **events**, **policies** and **capabilities** (what each agent can do). The orchestrator is a harness for harnesses. Of the many orchestration patterns (networks, supervisors, hierarchies, custom graphs), this lecture takes a **process-oriented** one.

## An organisation is a collection of processes

An organisation's **operational footprint**, everything it does, can be viewed as a collection of **processes**. Each case (one customer request, one order) leaves a **trace**: the sequence of activities performed for it. Process mining (van der Aalst) discovers a process model from a log of such traces.

> [!example] Handling compensation requests
> The most frequent trace in the log is register request, examine casually, check ticket, decide, reject request. Other traces examine thoroughly, pay compensation, or reinitiate the request and go round again. From many such traces one can discover a model in which the examination runs in parallel with the ticket check, a decision follows, and then payment, rejection or another round.

Industry has ready-made notations for such models, such as **BPMN** (Business Process Model and Notation), with activities, gateways (decision points) and lanes for who is responsible. Seeing work as processes gives three things:

- **Distributed management.** Processes draw clear sub-organisational boundaries for sharing out work. The task "Prepare shipment" in the order process can itself be a whole sub-process, "Shipment management", in which "Analyse inventory" and "Select contractor" run in parallel.
- **Inter-organisational interfaces.** Processes are **communication artifacts** that autonomous parties can exchange. Mandates, contracts, regulations, requests and information pass between an institution, a contractor and an auditor; each can carry a process model, and each exchange is a type of communicative act: directive, assertion, commitment or declaration (for example the contract is a commitment and the information an assertion).
- **Social simulation.** Processes represent **behavioural contracts** that can vary over time and per individual, and **game-theoretic measures** can be applied to process models to assess agent populations, for example to spot an agent that becomes a bottleneck through which every case has to pass.

## Petri nets: processes with precise semantics

A [[Petri Net|Petri net]] is a graphical notation with a formal semantics for process execution. It supports the basic primitives of **control flow** (what happens after what) and **concurrency** (what can happen at the same time).

(Background added here, standard Petri net theory.) A Petri net has **places** (circles: conditions or buffers), **transitions** (bars or boxes: activities or events) and arcs. Arcs always run from a place to a transition or from a transition to a place. A transition's **input places** are those with an arc into it, its **output places** those it points to. Places hold **tokens** (dots); the distribution of tokens over the places is the **marking**, the state of the process, and the starting distribution is the **initial marking**.

> [!definition] Petri net
> A graphical notation and formal semantics for process execution, supporting the fundamental primitives of control flow and concurrency. A transition is **enabled** when every input place holds a token; **firing** it consumes one token from each input place and produces one in each output place.

The four primitives. In the diagrams, (s1) is a place, |t1| a transition, ● a token.

```
Chain
(s1 ●) → |t1| → (s2)
After t1 fires:
(s1) → |t1| → (s2 ●)
t1 moves the token on: a sequence.

Synchronisation
(s1 ●) ─┐
        ├→ |t1| → (s3)
(s2 ●) ─┘
t1 needs both tokens, so it waits for both.

Parallelisation
             ┌→ (s2)
(s1 ●) → |t1|┤
             └→ (s3)
t1 starts two branches at once.

Selection
       ┌→ |t1| → (s2)
(s1 ●) ┤
       └→ |t2| → (s3)
t1 and t2 compete for one token:
firing one disables the other.
```

### Reachability graphs and design-time analysis

From a Petri net we can derive its **reachability graph**: every marking the net can reach from its initial marking, with an edge for each firing. Because its edges are labelled with transitions, it is a **labelled transition system (LTS)**: states plus labelled moves between them. We can then perform static **design-time analysis** on it, checking properties before the system ever runs.

**Example.** Places $p_0, p_1, p_2$; $t_0$ takes the token from $p_0$ and puts one in $p_1$ and one in $p_2$ (parallelisation); $t_1$ consumes from $p_1$ and $t_2$ from $p_2$, and neither produces anything. Writing a marking as the set of marked places (enough here, since no place ever holds more than one token), the reachability graph is:

```mermaid
flowchart TD
  A["{p0}"] -- t0 --> B["{p1, p2}"]
  B -- t1 --> C["{p2}"]
  B -- t2 --> D["{p1}"]
  C -- t2 --> E["∅"]
  D -- t1 --> E
```

The diamond is what concurrency looks like in a reachability graph: $t_1$ and $t_2$ can fire in either order, and both orders end in the empty marking.

> [!definition] Reachability graph
> The graph of all markings reachable from the initial marking, with an edge labelled $t$ from $M$ to $M'$ when firing $t$ in $M$ gives $M'$. It is a labelled transition system on which static design-time analysis can be performed.

## Norms attached to the process

**Normative control**: behavioural **policies** can be attached to the execution model of the Petri net and affect the runtime. A transition guarded by a policy is checked when it is about to fire: if the policy passes, the transition completes; if it fails, the transition is rejected.

Norms can also be written as **duties** of agents, such as "eventually produce the report". (Added here: how a duty is checked. A policy acts at runtime, one firing at a time. A duty is a property of whole runs, so it is checked on the reachability graph: "eventually X" is violated if a reachable marking has no outgoing edges, so nothing can fire any more, and X never happened on the way there.)

## Worked example: API cost monitoring

Two agents share a database. The **report agent** creates a query and then produces a report; its duty is **"eventually produce report"**. The **billing agent** classifies the current API cost as high or low impact; its duty is **"if high impact, eventually stop service"**. Producing the report and stopping the service both need the **database lock**, a place holding a single token. High impact and Low impact compete for the billing token in $b_0$ (a selection). (Place names $r_0, \dots$ added here.)

```mermaid
flowchart LR
  r0(("r0 ●")) --> CQ["Create query"] --> r1(("r1")) --> PR["Produce report"] --> r2(("r2"))
  L(("Database lock ●")) --> PR
  L --> SS
  b0(("b0 ●")) --> HI["High impact"] --> b1(("b1")) --> SS["Stop service"] --> b2(("b2"))
  b0 --> LI["Low impact"] --> b2
```

**Run 1, low impact.** Create query and Low impact fire. Produce report takes the lock and finishes. The report exists, and the billing agent had nothing to stop. All good.

**Run 2, high impact.** Create query and High impact fire. Now Produce report and Stop service are both waiting for the single lock token, a selection between them. If Produce report fires first, it consumes the lock and nothing ever puts it back. Stop service can never become enabled, and the billing token waits in $b_1$ forever. **The service is never stopped: the billing agent's duty is violated.** (Added here: if Stop service fired first, the report would never be produced, which violates the report agent's duty instead.)

**The fix: we never returned the lock.** Behind each agent's final place ($r_2$ and $b_2$), add a small release transition that takes that token and puts the lock back. Whichever agent goes first now frees the lock for the other. (Added here: Low impact also ends in $b_2$ without ever taking the lock, so after a low-impact run the release behind $b_2$ creates a second lock token. A precise fix returns the lock only on the path that took it.)

(Added here: how design-time analysis would catch it.) The high-impact part of the original net's reachability graph, writing $L$ for the lock token:

```mermaid
flowchart TD
  A["{r1, b1, L}"] -- Produce report --> B["{r2, b1}: stuck, billing duty open"]
  A -- Stop service --> C["{r1, b2}: stuck, report duty open"]
```

Both end markings have no outgoing edges while a duty is still open, so a search over reachable markings finds both violations before any agent runs. Every high-impact run of the original net ends in one of these two, whatever the order of the earlier firings; every low-impact run ends in $\{r_2, b_2\}$ with both duties met. With the fix, both branches continue to a marking where both duties are met.

## Checking behaviour against the model

### Conformance checking

Process models help identify **deviations from expected behaviour**. [[Conformance Checking|Conformance checking]] compares an **event log** (what actually happened, case by case) with the process model, by **aligning** each trace with a run of the model.

> [!example] Aligning a trace
> Model: Compose → Notify → Pin. Case 01 in the log is Compose → Notify → Pin, which fits. Case 02 is Compose → Preview → Notify.
>
> | | Step 1 | Step 2 | Step 3 | Step 4 |
> |---|---|---|---|---|
> | **Log** | Compose | Preview | Notify | ≫ |
> | **Model** | Compose | ≫ | Notify | Pin |
> | **Move** | match | log only | match | model only |
>
> (≫ marks "no step here", the usual symbol in process mining.) Preview happened but the model does not allow it there: a **log-only move**. Pin is required by the model but never happened: a **model-only move**.

> [!definition] Conformance checking
> Using a process model to identify deviations from expected behaviour in an event log. An alignment pairs each trace with a run of the model; steps are **matches** (both), **log-only moves** (happened, but not allowed by the model) or **model-only moves** (required by the model, but missing from the log).

### Normative monitoring, ex-ante and ex-post

Process models let us **explore the operational space and detect undesirable states in our norms**. Norms live at an institutional layer, the process at an operational layer. The norms say which states are acceptable; the process says which states can be reached. Exploring the reachable states while tracking whether each duty is active, met or impossible shows where a norm breaks.

> [!example] A duty that becomes impossible
> Institutional layer: a duty to **deploy a service**. Operational layer: allocate a virtual machine (VM) from a **fixed capacity**, then either deploy or release it. After allocation the state is "duty active, VM allocated". **Deploy** leads to "duty met, service running". **Release** leads to "duty active, no capacity": the duty still holds but can never be met, because there is no replacement capacity. The duty has become **impossible**. (Reading added here: release gives the allocated VM up before anything is deployed, and the model has no path back to allocation.)

This analysis can happen at **design time (ex-ante)**, by exploring the reachable states of the model before running, or against **observed execution traces (ex-post)**, by checking what agents actually did. (Added here: conformance checking asks "did the trace follow the model?"; ex-post normative monitoring asks "did the trace meet the duties?".)

## Paprika: agents inside a process

**Paprika** is the speaker's framework for multi-agent orchestration. It has three parts:

```mermaid
flowchart LR
  PM["Process model"] -- "announce (task enabled)" --> S["Scheduler"]
  S -- announce --> AR["Agent repository: agent configurations"]
  AR -- complete --> S
  S -- "complete (transition fires)" --> PM
```

The **process model** is a Petri net (in the demo, the order process) whose tasks are its transitions. A **process instance** is one run of the process (one order); its **process version** is the model it runs. When a task becomes enabled, the **scheduler** **announces** it to an agent from the **agent repository** whose configuration has the needed capabilities: Check payment goes to the payments agent, Prepare shipment and Handle delivery to the shipment agent. When the agent finishes, the scheduler reports **complete** to the process model, and the transition fires.

### Memory split by lifetime

Paprika places the memory types of [[AGAI-L08 - Tools, Memory and Planning|Lecture 8]] ([[Agent Memory]]) in the process.

**Working memory lives only within a transition (short-term).** When a task becomes enabled, the scheduler **instantiates a session** for the agent; its context exists for that task and is then dropped. More granular tasks mean shorter sessions, so they avoid **context rot** (the more tokens in the context, the worse the model recalls what is in it).

**Episodic memory is stored in the marking chain (long-term).** The process keeps every marking it passed through:

```mermaid
flowchart LR
  I["Process instance i1"] -- of version --> V["Process version v1"]
  I -- initial marking --> M0
  I -- current marking --> M2
  M0 -- next --> M1 -- next --> M2
  M1 -- result of --> F["Firing f1"]
  F -- fires --> T["Transition t1"]
  F -- consumed --> T0["Token τ0 (in p_in)"]
  F -- produced --> T1["Token τ1 (in p_out)"]
```

Each instance starts from a copy of its process version's initial marking. The *next* links give a **temporal** model of the history (what happened in which order); the *result of*, *consumed* and *produced* links give a **causal** one (which firing created this state, using which tokens).

**Semantic memory is attached to token data and curated in a knowledge base (long-term)**, by users or agents. In Paprika tokens carry data, such as a reference to a file or (@amy, msg). A token can reference File A; the knowledge graph says File A belongs to the R&D department and is owned by Bob, whose supervisor is Amy. When an agent runs the task, a graph query starts from the instance's current marking, finds the token at the task and follows its references, returning the task, file, department, owner and supervisor. This does not replace retrieval ([[AGAI-L09 - Agentic Retrieval|Lecture 9]]); it is one source of domain-relevant information.

### Traceability through the lowest interface

The question: **can we keep track of the impure side effects produced by agents** (changes to the world outside them: a message sent, a file written) **without compromising on granularity?** The process records which firing **triggered** which agent **action**, and which **side effect** that action **produced**.

The key observation: **tools always rely on other tools until they reach the lowest abstraction.** An outreach agent may use chat tools (post_message, pin_message) and email (send_email); a scheduling agent may use email and calendar tools (find_slot, set_reminder). All of them bottom out in a few **primitive operations**: network I/O (send, receive), file I/O (read, write), the clock (now, set_timer). **If we control that interface, we can track every side effect produced by the agents**, whatever task-level tools they use ([[Tool Calling]]).

> [!example] Notify Amy
> The process reaches the task Notify with token data (@amy, msg). Two agents could do it, through different MCP servers:
> - the **messaging agent** via a direct server: `notify(u, s)` runs `c ← lookup(u)` then `post(c, s)`, two atomic calls;
> - the **outreach agent** via a broadcast server: `broadcast(U, s)` runs `lookup` and `post` for every recipient in U.
>
> Both are built on the same primitive operations, `lookup` (user to channel, in the Directory) and `post` (channel and message, in the Chat). The run:
> 1. the process schedules Notify(@amy, msg);
> 2. the scheduler selects the outreach agent, which calls `broadcast([@amy], msg)`;
> 3. this becomes the atomic calls `lookup(@amy)` and `post(c, msg)`;
> 4. the side effect is recorded: Amy's chat history goes from [...] to [..., msg];
> 5. the result returns to the agent;
> 6. the process fires the transition with the result.
>
> Had the messaging agent been chosen, the primitive calls and the recorded side effect would be the same.

**Composition and inter-agent communication can also be effect-based**, which keeps traceability across process boundaries. When one process sends a message, the send action writes a message **effect**; another process's wait action reads that effect. Both traces record the step, so the hand-off between processes, or from a task to its sub-process, stays traceable.

### Asynchronous execution

The process synchronises runtime logic with agentic execution through **internal and external transitions**. In the outer process, Compose message produces the token (@amy, msg) in Message ready. Notify is a task whose inside is a subnet, and its output place, Post references ready, feeds the next task, Pin announcements. The subnet:

```mermaid
flowchart TD
  MR(("Message ready ●")) --> D["Dispatch (runtime)"] --> DP(("Dispatched")) --> A["Accept (agent)"] --> R(("Running"))
  R --> C["Complete (agent)"] --> PR(("Post references ready"))
  R --> F["Fail (agent)"] --> FL(("Failed")) --> DR["Decide retry (runtime)"] --> RQ(("Retry?"))
  RQ -- yes --> RQU["Requeue (runtime)"] --> MR
  RQ -- no --> Q["Quarantine (runtime)"] --> QD(("Quarantined")) --> FS["Flush (agent)"]
```

**Internal (runtime) transitions** are fired by the runtime itself. **External transitions** fire when the agent reports an event: accept, complete, fail, and flush at the end of the quarantine branch. The runtime dispatches the task and then waits; the agent's events arrive whenever they arrive. So agents run asynchronously, and failure has a defined path inside the model: retry, or quarantine (set the task aside).

### What kind of system Paprika is

Paprika is a **multi-agent system**. On the three orchestration dimensions of [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems|Lecture 10]] (topology, flow, adaptivity), it has a **centralised topology** (the scheduler), **parallel** flow (concurrent branches run at once) and an **(instance-wise) static workflow**: each process instance follows a fixed model, its branches (such as payment ok or not ok) are predefined paths, and the model itself does not change while the instance runs. Its agents are **not fully autonomous**: they do the tasks the process hands them. The first three are strengths; the last two are limits, and they raise two questions: **can we introduce adaptivity?** And **can we still use process models to monitor autonomous agents?**

## Adaptive multi-agent systems

### Why adapt

- **Goals change.** Objectives can be time-sensitive or set by predictable environmental conditions. In the cooking game Overcooked, a new recipe arrives and the kitchen has to reorganise.
- **Values change.** Even a for-profit organisation may have secondary values to uphold (sustainability, fairness, quality, innovation) while still aiming for utility (profit).
- **Norms change.** Since February 2025 the EU AI Act has prohibited inferring emotions from biometric data in educational institutions and workplaces. A tutoring process that tracks a student's frustration via webcam and lets the AI decide to give a hint has to become one where the student requests help and a teacher approves the hint.
- **The environment changes.** In a warehouse, the robot that carries parcels from packing to the loading dock goes offline. Through A2A discovery ([[Agent2Agent Protocol (A2A)]]) the system finds a packing cart and a dock tug, and the adapted process uses the cart, a scan that triggers pickup, and the tug. **Processes should outlive the agents enacting them and infrastructural issues** when possible.

These four affect each other (values guide which goals come first, a changed environment tests commitments, norms change work practices). But an organisation has only **limited control over some of them, and others are exogenous constraints** imposed from outside. Goals and values are marked plus, norms and environment minus. A likely reading, not spelled out: the organisation sets its goals and values itself, has limited control over norms, and faces the environment as an exogenous constraint.

### What to adapt

All three answers continue the API cost monitoring example.

- **The process model.** If the agents are autonomous, we still want our **descriptive model** to match realistic scenarios: it should describe what agents actually do. The running example is the API cost monitoring net with the lock returned.
- **The agent population.** Agents have different **capabilities**, which make them more or less suitable for a given job. In the example, a **control plane agent** (an agent that operates the infrastructure, able to start and stop services) is added and takes over Stop service.
- **Responsibility assignment.** **Responsibilities should be commensurate to the capabilities of the agents.** The duty "if high impact, eventually stop service" moves from the billing agent to the control plane agent. (An added explanation: a duty held by an agent that cannot carry it out can only be violated.)

## What to be able to answer

- The three control problems (local intentionality, collective bias, coordination entropy), agency as a spectrum, autonomy as a design parameter, orchestration as meta-harnessing.
- Petri net places, transitions, tokens, markings and the firing rule; the four primitives; building a reachability graph and why it is an LTS; design-time analysis.
- Normative control and duties; the API cost monitoring violation, its cause and its fix.
- Conformance checking with log-only and model-only moves; normative monitoring ex-ante and ex-post.
- Paprika's scheduler, its three memory components and context rot, traceability through primitive operations, effect-based composition, internal and external transitions, and its place on the orchestration dimensions.
- Why a multi-agent system adapts (goals, values, norms, environment) and what it adapts (process model, agent population, responsibility assignment).

Full model answers are in the exam questions below.

## Exam questions

> [!exam]- A Petri net has places $p_0, p_1, p_2$ with one token in $p_0$. Transition $t_0$ consumes from $p_0$ and produces into $p_1$ and $p_2$; $t_1$ consumes from $p_1$ and $t_2$ from $p_2$. (a) Explain the firing rule. (b) Draw the reachability graph. (c) What shows concurrency in it, and why is it a labelled transition system? (d) What is design-time analysis?
> **Key points:** enabled when every input place has a token, firing consumes one per input place and produces one per output place; graph {p0} →t0→ {p1,p2} →t1→ {p2} →t2→ ∅ and {p1,p2} →t2→ {p1} →t1→ ∅; the diamond: t1 and t2 fire in either order and reach the same marking; states are markings and edges are labelled with transitions; static checking of properties on the graph before running.
>
> (a) A transition is enabled when each of its input places holds a token. Firing it consumes one token from each input place and produces one token in each output place; the new distribution of tokens is the next marking.
>
> (b) From $\{p_0\}$ only $t_0$ is enabled, giving $\{p_1, p_2\}$. There both $t_1$ and $t_2$ are enabled: $t_1$ gives $\{p_2\}$ and $t_2$ gives $\{p_1\}$. From $\{p_2\}$, $t_2$ gives $\emptyset$; from $\{p_1\}$, $t_1$ gives $\emptyset$.
>
> (c) The diamond from $\{p_1, p_2\}$ to $\emptyset$: $t_1$ and $t_2$ do not compete for tokens, so they can fire in either order and both orders reach the same marking. The graph's states are markings and each edge is labelled with the transition that fired, so it is a labelled transition system.
>
> (d) Checking properties of the process on its reachability graph before anything runs: for example whether a state where a duty can no longer be met, or where nothing can fire, is reachable.

> [!exam]- In the API cost monitoring example, a report agent (create query, then produce report; duty: eventually produce report) and a billing agent (high or low impact; if high, stop service; duty: if high impact, eventually stop service) share a database lock, a place with one token that both Produce report and Stop service consume. (a) Show a run in which a duty is violated. (b) What is the fix? (c) How would design-time analysis have found the problem? (d) How could the system be adapted by changing the agent population and the responsibility assignment?
> **Key points:** high impact, Produce report takes the lock first, lock never returned, Stop service never enabled, billing duty violated; fix: return the lock after each agent finishes; the reachable marking {report done, billing waiting} with no enabled transition and an open duty; add a control plane agent able to stop services and move the duty to it, since responsibilities should match capabilities.
>
> (a) Create query and High impact fire. Produce report and Stop service now both need the single lock token. If Produce report fires first, it consumes the lock and nothing puts it back, so Stop service is never enabled and the billing token waits forever. The service is never stopped: the billing agent's duty is violated. (Symmetrically, if Stop service went first, the report would never be produced.)
>
> (b) Return the lock: behind each agent's final place, add a release transition that puts the lock token back, so whichever agent goes first frees it for the other.
>
> (c) Build the reachability graph of the original net. From the marking $\{r_1, b_1, L\}$ (query created, high impact, lock free), Produce report leads to $\{r_2, b_1\}$ and Stop service to $\{r_1, b_2\}$. Both have no outgoing edges: in the first the duty "if high impact, eventually stop service" is still open, in the second "eventually produce report". A duty "eventually X" is violated when a reachable marking has no outgoing edges and X never happened on the way. Finding these markings is a search over reachable markings, done before any agent runs.
>
> (d) Agents have different capabilities that make them more or less suitable for a job. A control plane agent, which operates the infrastructure, is added to the population and performs Stop service. Responsibilities should be commensurate with capabilities, so the duty "if high impact, eventually stop service" moves from the billing agent to the control plane agent.

> [!exam]- (a) What is conformance checking? Align the trace Compose → Preview → Notify with the model Compose → Notify → Pin and name each move. (b) What is normative monitoring, and what is the difference between doing it ex-ante and ex-post? Use the example of a duty to deploy a service on a fixed-capacity VM.
> **Key points:** compare an event log with the process model to find deviations from expected behaviour; Compose match, Preview log-only, Notify match, Pin model-only; explore the operational space for states undesirable under the norms; deploy meets the duty, release leaves the duty active with no capacity, so the duty is impossible; ex-ante at design time on reachable states, ex-post on observed execution traces.
>
> (a) Conformance checking uses a process model to identify deviations from expected behaviour in an event log, by aligning each trace with a run of the model. Compose appears in both (match). Preview appears only in the log, where the model does not allow it (log-only move). Notify appears in both (match). Pin is required by the model but never happened (model-only move). Case 02 therefore deviates in two places.
>
> (b) Normative monitoring uses the process model to explore the operational space and detect states that are undesirable under the norms. With a duty to deploy a service, allocating a VM from fixed capacity leads to "duty active, VM allocated". Deploying meets the duty. Releasing the VM leaves the duty active with no capacity and no replacement, so the duty becomes impossible. Ex-ante monitoring finds this at design time by exploring the reachable states of the model; ex-post monitoring checks observed execution traces of what the agents actually did.

> [!exam]- (a) Describe the three memory components of Paprika and where each is stored. (b) Why do more granular tasks help? (c) Why does the marking chain give both a temporal and a causal model of the history?
> **Key points:** working memory lives only within a transition, a session instantiated when the task becomes enabled (short-term); episodic memory in the marking chain (long-term); semantic memory attached to token data and curated by users or agents in a knowledge base (long-term), one source of domain information beside retrieval; granular tasks keep sessions short and avoid context rot; next links order markings (temporal), result-of, consumed and produced link each marking to the firing and tokens that caused it (causal).
>
> (a) **Working memory** lives only within a transition: when a task becomes enabled, the scheduler instantiates a session for the agent, and its context exists only for that task (short-term). **Episodic memory** is the marking chain: every marking the instance passed through, from a copy of its version's initial marking to the current one (long-term). **Semantic memory** is attached to token data and curated by users or agents in a knowledge base (long-term): a token references File A, which belongs to R&D and is owned by Bob, whose supervisor is Amy; a graph query brings these facts to the task. It is one source of domain-relevant information and does not replace retrieval.
>
> (b) Each task gets a fresh, short session, so the context never grows long. That avoids context rot: the more tokens in the context, the worse the model recalls information from it.
>
> (c) Markings are linked by *next*, which orders the states in time. Each marking is also linked to the firing it resulted from, and the firing to the transition it fired and the tokens it consumed and produced, which says why each state came about.

> [!exam]- (a) Why can Paprika track every side effect its agents produce, whatever tools they use? Illustrate with the task Notify(@amy, msg), which a messaging agent and an outreach agent could both perform. (b) How does Paprika handle asynchronous agent execution?
> **Key points:** tools rely on other tools down to the lowest abstraction; control the primitive interface and every side effect passes through it; notify and broadcast both reduce to lookup and post; the side effect (msg in Amy's chat) is recorded and linked to the firing; internal (runtime) transitions such as dispatch, decide retry, requeue, quarantine fire by themselves; external transitions fire on agent events such as accept, complete, fail; failure has a retry or quarantine path.
>
> (a) Task-level tools always rely on other tools until they reach the lowest abstraction: network I/O, file I/O, the clock, or here the Directory and Chat operations. If the runtime controls that interface, every side effect passes through it and can be recorded, linked to the agent action and the firing that triggered it. For Notify(@amy, msg), the messaging agent's direct MCP server runs `notify`, which calls `lookup(@amy)` and `post(c, msg)`; the outreach agent's broadcast server runs `broadcast([@amy], msg)`, which calls the same two operations for each recipient. Either way the same primitive calls happen and the same side effect is recorded: msg is appended to Amy's chat history. The result goes back to the agent and the process fires the transition.
>
> (b) Through internal and external transitions. Internal (runtime) transitions are fired by the runtime itself: dispatching the task, deciding whether to retry after a failure, requeueing, quarantining. External transitions fire when the agent reports an event: accept, complete, fail, and flush at the end of the quarantine branch. The process dispatches and then waits for events, so agents run asynchronously, and a failure follows a defined path in the model (retry or quarantine).

> [!exam]- (a) Place Paprika on the three orchestration dimensions (topology, flow, adaptivity) and state its two limits. (b) Give the four reasons why a multi-agent system needs to adapt, with an example of each. (c) What three things can be adapted?
> **Key points:** centralised (scheduler), parallel task execution, instance-wise static workflow; limits: static workflow, agents not fully autonomous; goals (new recipe in Overcooked), values (secondary values such as sustainability), norms (EU AI Act ban on emotion inference in schools and workplaces), environment (offline warehouse robot replaced via A2A discovery); some under limited control, others exogenous; process model (descriptive, kept realistic), agent population (capabilities), responsibility assignment (commensurate with capabilities).
>
> (a) Topology: centralised, since the scheduler assigns every task. Flow: parallel, since concurrent branches of the process run at once. Adaptivity: static per instance, since each process instance follows a fixed model whose branches (payment ok or not ok) are predefined paths, and the model does not change while the instance runs. Its limits are that static workflow and that its agents are not fully autonomous: they perform the tasks the process hands them.
>
> (b) **Goals** change: objectives can be time-sensitive, as when a new recipe arrives in Overcooked. **Values** change: a for-profit organisation may uphold secondary values such as sustainability or fairness while aiming for utility (profit). **Norms** change: since February 2025 the EU AI Act prohibits inferring emotions from biometric data in education and workplaces, so a tutoring process that reads frustration from a webcam must become one where the student asks for help and a teacher approves the hint. The **environment** changes: a warehouse robot goes offline, and through A2A discovery a packing cart and a dock tug take over; processes should outlive the agents enacting them. The four affect each other, and the organisation has limited control over some while others are exogenous.
>
> (c) The **process model**, which for autonomous agents should stay a descriptive model matching realistic scenarios; the **agent population**, since agents' capabilities make them more or less suitable for a job; and the **responsibility assignment**, since responsibilities should be commensurate with capabilities.

> [!exam]- Multiple choice (one answer). In conformance checking, a step that the process model requires but that never appears in the event log is a:
> **Key points:** model-only move; log-only is the reverse; a match appears in both; a deadlock is a reachability property.
>
> (a) Log-only move (b) Model-only move (c) Match (d) Deadlock
>
> **Answer: (b).** A log-only move is an event that happened but the model does not allow there, a match appears in both, and a deadlock is a reachable marking, other than the intended end, in which nothing can fire.

> [!exam]- Multiple selection (select all that apply). Which statements about Paprika are correct?
> **Key points:** centralised topology and parallel execution; working memory lives only within a transition; episodic memory is the marking chain; workflow is static per instance; agents are not fully autonomous.
>
> (a) Its topology is centralised. (b) An agent's working memory lasts for the whole process instance. (c) Episodic memory is stored in the marking chain. (d) The process model can be changed while an instance is running. (e) Tasks can execute in parallel.
>
> **Answer: (a), (c), (e).** Working memory lives only within one transition, and the workflow is static per instance: execution paths are predefined.

## Flashcards

> [!card]- What is local intentionality as a problem of LLM agents?
> An agent's alignment does not stay consistent as its context changes.

> [!card]- What is collective bias in multi-agent systems?
> A bias emerging in a freely communicating group that no single agent was given.

> [!card]- What is coordination entropy in multi-agent systems?
> Natural-language communication and hand-offs between agents often produce errors and failures.

> [!card]- Which three interfaces does an agent sit between, following Miehling et al.?
> Human-agent, agent-agent and agent-environment.

> [!card]- What is the aim of governing a multi-agent system, according to Marino?
> Map agent responsibilities onto a traceable organisational design, for auditability and control.

> [!card]- What does it mean that autonomy should be a design parameter?
> The granularity at which work is left to agents, from one agent to a fixed workflow, is chosen deliberately.

> [!card]- Why is multi-agent orchestration a meta-harnessing problem?
> An orchestrator harnesses several harnessed agents, through scheduling, events, policies and capabilities.

> [!card]- What do processes give an organisation as distributed management?
> Clear sub-organisational boundaries for sharing out work internally.

> [!card]- Why are processes inter-organisational interfaces?
> They are communication artifacts that autonomous parties can exchange.

> [!card]- What do processes represent in social simulation?
> Behavioural contracts that can vary over time and per individual.

> [!card]- What is the marking of a Petri net?
> The distribution of tokens over its places: the current state.

> [!card]- When is a Petri net transition enabled?
> When every one of its input places holds a token.

> [!card]- What happens when a Petri net transition fires?
> It consumes a token from each input place and produces one in each output place.

> [!card]- Which Petri net primitive has one transition that needs tokens from two places?
> Synchronisation.

> [!card]- How does selection work in a Petri net?
> Two transitions compete for one token; firing one disables the other.

> [!card]- What is a reachability graph?
> All markings reachable from the initial marking, linked by labelled transition firings.

> [!card]- What is the graph of all markings reachable from the initial marking called?
> The reachability graph.

> [!card]- Why is a reachability graph a labelled transition system?
> Its states are markings and each edge is labelled with the transition that fired.

> [!card]- How does concurrency appear in a reachability graph?
> As a diamond: two transitions fire in either order and reach the same marking.

> [!card]- What is design-time analysis of a process?
> Checking properties on the reachability graph before the system runs.

> [!card]- What is normative control on a Petri net?
> Policies attached to the execution model decide at runtime whether a transition may fire.

> [!card]- In the API cost monitoring example, why is the billing agent's duty violated?
> Produce report takes the database lock and never returns it, so Stop service never fires.

> [!card]- In the original API cost monitoring net with high impact, why is some duty always violated?
> Whichever agent takes the lock first never returns it, so the other's duty can never be met.

> [!card]- What fixes the API cost monitoring net?
> Returning the database lock after each agent finishes.

> [!card]- What does conformance checking compare?
> An event log with a process model, to find deviations from expected behaviour.

> [!card]- What is a log-only move in an alignment?
> An event that happened but the model does not allow at that point.

> [!card]- What is a step that happened in the log but the model does not allow there called?
> A log-only move.

> [!card]- What is a model-only move in an alignment?
> A step the model requires that never happened in the log.

> [!card]- What distinguishes ex-ante from ex-post normative monitoring?
> Ex-ante explores reachable states at design time; ex-post checks observed execution traces.

> [!card]- A VM is released before the service is deployed, and no capacity remains. What has happened to the duty to deploy?
> It is still active but has become impossible.

> [!card]- In Paprika, what does the scheduler do?
> Announces enabled tasks to suitable agents and reports their completion back to the process.

> [!card]- Why do more granular tasks help LLM agents in Paprika?
> Shorter sessions avoid context rot.

> [!card]- Why does Paprika's marking chain give a causal model of the history?
> Each marking links to the firing and the tokens it consumed and produced.

> [!card]- Where does Paprika's semantic memory live?
> Attached to token data, curated by users or agents in a knowledge base.

> [!card]- Does Paprika's semantic memory replace retrieval?
> No, it is one source of domain-relevant information.

> [!card]- In Paprika's trace, how is a firing linked to a side effect?
> The firing triggers an agent action, which produces the side effect.

> [!card]- How can Paprika track every side effect agents produce?
> By controlling the lowest tool interface, the primitive operations every tool relies on.

> [!card]- What keeps traceability across process boundaries in Paprika?
> Effect-based composition: a send writes a message effect that another process reads.

> [!card]- What is the difference between internal and external transitions in Paprika?
> Internal ones are fired by the runtime; external ones fire on agent events.

> [!card]- Where is Paprika on the three orchestration dimensions?
> Centralised topology, parallel execution, static workflow per instance.

> [!card]- Name the four reasons a multi-agent system has to adapt.
> Goals, values, norms and the environment change.

> [!card]- What should processes outlive, when possible?
> The agents enacting them and infrastructural issues.

> [!card]- Name the three things that can be adapted in a multi-agent system.
> Process model, agent population, responsibility assignment.

> [!card]- What should responsibilities of agents be commensurate with?
> Their capabilities.

> [!card]- Why can a duty held by an agent that cannot perform it only be violated?
> Nothing in its power can make the required step happen.

> [!card]- True or false: A Petri net transition is enabled as soon as one of its input places holds a token.
> **False.** Every input place must hold a token.

> [!card]- True or false: In an alignment, a log-only move is an event the model does not allow at that point.
> **True.** The event happened, but the model has no step there.

> [!card]- True or false: In Paprika, episodic memory lives only within a single transition.
> **False.** Working memory does; episodic memory is the long-term marking chain.

> [!card]- True or false: Normative monitoring can only be done on observed execution traces.
> **False.** It can also be done ex-ante, on the model's reachable states at design time.

> [!card]- Multiple selection: which are Petri net primitives for control flow and concurrency? (a) Chain (b) Synchronisation (c) Parallelisation (d) Selection (e) Retrieval
> (a), (b), (c), (d). Retrieval is not a Petri net primitive.

> [!card]- Multiple selection: what can be adapted in a multi-agent system? (a) Process model (b) Agent population (c) Responsibility assignment (d) The EU AI Act
> (a), (b), (c). Norms such as the AI Act are an exogenous reason to adapt.

## Links

- **Course:** [[AGAI - Overview|Course overview]]
- **Related lectures:** [[AGAI-L13a - Coding Agents]] (the first part of Lecture 13), [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems]] (harnesses, orchestration dimensions, MCP, A2A), [[AGAI-L11 - Agentic AI Evaluation]] (Cemri et al.'s failure taxonomy), [[AGAI-L08 - Tools, Memory and Planning]] (memory types, context rot), [[AGAI-L09 - Agentic Retrieval]] (retrieval), [[AGAI-L06b - What Would Make a Chatbot an Agent]] (when a system counts as an agent)
- **Concepts:** [[Petri Net]], [[Conformance Checking]], [[Multi-Agent System]], [[Agent Harness]], [[Agent Memory]], [[LLM Agent]], [[Tool Calling]], [[Agent2Agent Protocol (A2A)]]
- **Source:** Agentic Artificial Intelligence, Lecture 13 part 2, "Governance of Agentic Processes for Transparent Organisational Automation", guest lecture by Andrea Marino, UvA, 8 December 2026.
- **Works cited:** M. Li et al., "NeedleBench: Evaluating LLM retrieval and reasoning across varying information densities", arXiv:2407.11963 (2024). M. Cemri et al., "Why do multi-agent LLM systems fail?", arXiv:2503.13657 (2025). E. Miehling et al., "Agentic AI needs a systems theory", arXiv:2503.00237 (2025). W. van der Aalst and B. van Dongen, "Discovering Petri nets from event logs", Lecture Notes in Computer Science (2013). M. Grootendorst and J. Alammar, *An Illustrated Guide to AI Agents* (O'Reilly, 2026).
