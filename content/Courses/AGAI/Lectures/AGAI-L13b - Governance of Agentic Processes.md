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
> How do you keep a system of many LLM agents auditable and under control? Agents drift as their context changes, pick up group biases when they talk freely, and fail at hand-offs. Andrea Marino's (UvA) answer: treat orchestration as a meta-harnessing problem and model the organisation as **processes**.
>
> A [[Petri Net|Petri net]] says which tasks happen in which order and which can run at the same time. Its reachability graph finds, before anything runs, states where a **norm** (a duty such as "if impact is high, eventually stop the service") can no longer be met; the same model checks real logs afterwards ([[Conformance Checking|conformance checking]]). **Paprika** runs LLM agents inside such a process, with memory split by lifetime and every side effect traced through the lowest tool interface. Last: why a multi-agent system adapts, and what can be adapted.
>
> It feeds the final exam (multiple choice and short open questions); no mock exam covers it yet.

## Why multi-agent systems need governance

Agents' actions need to be traceable. Three things make LLM agents hard to control:

- **Local intentionality.** An agent's alignment (acting as its principal intends) does not stay consistent as its context changes. On NeedleBench (combine facts hidden in a long text), accuracy falls as there are more facts and the text gets longer.
- **Collective bias.** When agents communicate without structure, a bias can emerge in the group that no single agent was given.
- **Coordination entropy.** Natural-language communication and **hand-offs** (one agent passing work to another) often produce errors and failures.

**Agency is a spectrum** (Miehling et al.). Inside, an agent runs a loop: the LLM instructs its tools, gets a signal back, adapts. Outside, it sits between three interfaces: **human-agent** (task in, feedback out), **agent-agent**, and **agent-environment** (actions out, observations in). (Reading added here: how much agency a system has depends on how these interfaces are wired.)

> [!definition] The aim of governance
> For a **socially sustainable** deployment of artificial [[Multi-Agent System|multi-agent systems]], particularly for **auditability and control**, we want to **map agent responsibilities onto a traceable organisational design**.

### Autonomy as a design parameter

The same job, handling an incoming order, can be given to agents at different **design granularities**:

```
Coarse  Order → [Order management agent] → Handled
        (one agent decides everything)

Middle  Order → [Payments agent ⇄ Shipment agent] → Handled
        (a swarm: agents talk freely)

Fine    Order
          ├→ Check payment (not ok → stop)
          └→ Prepare shipment
        both done → Handle delivery → Handled
        (a workflow: the order of tasks is fixed)
```

The coarser the design, the more is left to the agents' judgement; the finer, the more the organisation fixes in advance. **How much autonomy agents get should be a deliberate choice.** The rest of the note builds tools for the fine end.

## Orchestration is a meta-harnessing problem

One agent is a **harnessing** problem ([[Agent Harness]], [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems|Lecture 10]]): memory, tools and planning are built around an LLM. Several agents make it **meta-harnessing**: an **orchestrator**, a harness for harnesses, sits above them. Its core is **scheduling**, built on **events**, **policies** and **capabilities** (what each agent can do). Among orchestration patterns (networks, supervisors, hierarchies, custom graphs), this approach is **process-oriented**.

## An organisation is a collection of processes

Everything an organisation does (its **operational footprint**) can be seen as a collection of **processes**. Each case (one order, one request) leaves a **trace**: the sequence of activities performed for it, such as register request, examine casually, check ticket, decide, reject request. **Process mining** (van der Aalst) discovers a process model from a log of many traces; notations such as **BPMN** (Business Process Model and Notation) draw such models. Seeing work as processes gives three things:

- **Distributed management.** Clear sub-organisational boundaries for sharing out work; a task such as "Prepare shipment" can itself be a sub-process.
- **Inter-organisational interfaces.** Processes are **communication artifacts** that autonomous parties (an institution, a contractor, an auditor) exchange in contracts, mandates, regulations and requests. Each exchange is a communicative act: directive, assertion, commitment or declaration.
- **Social simulation.** Processes represent **behavioural contracts** that vary over time and per individual, and **game-theoretic measures** on them can assess agent populations, for example spot an agent that becomes a bottleneck.

## Petri nets: processes with precise semantics

A [[Petri Net|Petri net]] is a drawing of a process with a precise meaning: from it you can say exactly which steps can happen next. It covers **control flow** (what happens after what) and **concurrency** (what can happen at the same time).

The parts (standard Petri net theory, added here):

- **Places** (circles): conditions or buffers, such as "payment checked".
- **Transitions** (bars or boxes): activities, such as "Check payment".
- **Arcs** join a place to a transition or a transition to a place, never two of the same kind. A transition's **input places** point into it; its **output places** are the ones it points to.
- **Tokens** (dots) sit in places. Where the tokens are, the **marking**, is the state of the process; the starting one is the **initial marking**.

Read a token as "this condition holds now". A transition is **enabled** (can happen) only when every input place holds a token. When it **fires**, it takes one token from each input place and puts one in each output place. Each firing gives a new marking; a run is a sequence of firings.

> [!definition] Petri net
> A graphical notation and formal semantics for process execution, supporting the fundamental primitives of control flow and concurrency. A transition is **enabled** when every input place holds a token; **firing** it consumes one token from each input place and produces one in each output place.

The four primitives. (s1) is a place, |t1| a transition, ● a token.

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

The **reachability graph** has every marking reachable from the initial marking as a node, and an edge for each firing, labelled with the transition that fired. States plus labelled moves make it a **labelled transition system (LTS)**. Checking properties on it before the system runs is static **design-time analysis**.

To build one: from the initial marking, fire each enabled transition to get the next markings, and repeat from every new marking until nothing new appears.

**Example.** One token in $p_0$. $t_0$ takes it and puts one token in $p_1$ and one in $p_2$ (parallelisation); $t_1$ consumes from $p_1$, $t_2$ from $p_2$, and neither produces anything. Writing a marking as the set of places holding a token (enough here: no place ever holds more than one token):

```mermaid
flowchart TD
  A["{p0}"] -- t0 --> B["{p1, p2}"]
  B -- t1 --> C["{p2}"]
  B -- t2 --> D["{p1}"]
  C -- t2 --> E["∅"]
  D -- t1 --> E
```

The diamond is what concurrency looks like: $t_1$ and $t_2$ do not compete for tokens, so they fire in either order and both orders end in the same marking.

> [!definition] Reachability graph
> The graph of all markings reachable from the initial marking, with an edge labelled $t$ from $M$ to $M'$ when firing $t$ in $M$ gives $M'$. It is a labelled transition system on which static design-time analysis can be performed.

## Norms attached to the process

**Normative control**: behavioural **policies** attached to the Petri net's execution model affect the runtime. When a guarded transition is about to fire, its policy is checked: pass, and the transition completes; fail, and it is rejected.

Norms can also be **duties** of agents, such as "eventually produce the report". (Added here: a policy acts at runtime, one firing at a time. A duty is about whole runs, so it is checked on the reachability graph. "Eventually X" is violated if a reachable marking has no outgoing edges, so nothing can fire any more, and X never happened on the way there.)

## Worked example: API cost monitoring

Two agents share a database. The **report agent** creates a query, then produces a report; duty: **"eventually produce report"**. The **billing agent** classifies the API cost as high or low impact; duty: **"if high impact, eventually stop service"**. Produce report and Stop service both need the **database lock**, a place with a single token. High impact and Low impact compete for the token in $b_0$ (a selection). (Place names added here.)

```mermaid
flowchart LR
  r0(("r0 ●")) --> CQ["Create query"]
  CQ --> r1(("r1"))
  r1 --> PR["Produce report"]
  PR --> r2(("r2"))
  L(("Database lock ●")) --> PR
  L --> SS
  b0(("b0 ●")) --> HI["High impact"]
  HI --> b1(("b1"))
  b1 --> SS["Stop service"]
  SS --> b2(("b2"))
  b0 --> LI["Low impact"]
  LI --> b2
```

**Low impact.** Create query and Low impact fire; Produce report takes the lock and finishes. The report exists and there was nothing to stop, so both duties are met.

**High impact.** Create query and High impact fire. Produce report and Stop service now both wait for the one lock token. If Produce report fires first, it consumes the lock and nothing puts it back: Stop service is never enabled and the billing token waits in $b_1$ forever. **The service is never stopped, so the billing agent's duty is violated.** (Added here: if Stop service fired first, the report agent's duty would be violated instead.)

**The fix: we never returned the lock.** Behind each agent's final place ($r_2$, $b_2$), add a release transition that puts the lock token back, so whoever goes first frees it for the other. (Added here: Low impact reaches $b_2$ without taking the lock, so after a low-impact run the release behind $b_2$ would create a second lock token. A precise fix returns the lock only on the path that took it.)

(Added here: how design-time analysis catches it.) Write $L$ for the lock token. The start is $\{r_0, b_0, L\}$; Create query and High impact lead to $\{r_1, b_1, L\}$. From there, the original net's reachability graph is:

```mermaid
flowchart TD
  A["{r1, b1, L}"] -- Produce report --> B["{r2, b1}"]
  A -- Stop service --> C["{r1, b2}"]
  B --- B2["stuck: billing duty open"]
  C --- C2["stuck: report duty open"]
```

Both end markings have no outgoing edges while a duty is open, so a search over reachable markings finds both violations before any agent runs. Every high-impact run ends in one of these two, whatever the order of the earlier firings; every low-impact run ends in $\{r_2, b_2\}$ with both duties met. With the fix, both branches go on to a marking where both duties are met.

## Checking behaviour against the model

### Conformance checking

[[Conformance Checking|Conformance checking]] finds **deviations from expected behaviour**: it compares an **event log** (what actually happened, case by case) with the process model by **aligning** each trace with a run of the model.

> [!example] Aligning a trace
> Model: Compose → Notify → Pin. Logged case: Compose → Preview → Notify.
>
> | | 1 | 2 | 3 | 4 |
> |---|---|---|---|---|
> | **Log** | Compose | Preview | Notify | ≫ |
> | **Model** | Compose | ≫ | Notify | Pin |
> | **Move** | match | log only | match | model only |
>
> (≫ means "no step here".) Preview happened but the model does not allow it there: a **log-only move**. Pin is required by the model but never happened: a **model-only move**.

> [!definition] Conformance checking
> Using a process model to identify deviations from expected behaviour in an event log. An alignment pairs each trace with a run of the model; steps are **matches** (both), **log-only moves** (happened, but not allowed by the model) or **model-only moves** (required by the model, but missing from the log).

### Normative monitoring, ex-ante and ex-post

Process models also let us **explore the operational space and detect undesirable states in our norms**. The norms (institutional layer) say which states are acceptable; the process (operational layer) says which can be reached. Tracking whether each duty is active, met or impossible in every reachable state shows where a norm breaks.

> [!example] A duty that becomes impossible
> Duty: **deploy a service**. Process: allocate a virtual machine (VM) from a **fixed capacity**, then deploy or release it. **Deploy**: duty met. **Release**: the state becomes "duty active, no capacity". The duty still holds but can never be met, since there is no replacement capacity: it is **impossible**. (Reading added here: release gives the VM up before anything is deployed.)

This can be done at **design time (ex-ante)**, exploring the model's reachable states before running, or on **observed execution traces (ex-post)**, checking what agents actually did. (Added here: conformance checking asks "did the trace follow the model?"; ex-post normative monitoring asks "did it meet the duties?".)

## Paprika: agents inside a process

**Paprika** is Marino's framework for multi-agent orchestration, in three parts:

```mermaid
flowchart LR
  PM["Process model"] -- "task enabled" --> S["Scheduler"]
  S -- announce --> AR["Agent repository"]
  AR -- complete --> S
  S -- "transition fires" --> PM
```

The **process model** is a Petri net whose transitions are tasks. A **process instance** is one run (one order) of a **process version** (the model). When a task becomes enabled, the **scheduler** **announces** it to an agent in the **agent repository** with the needed capabilities (Check payment to the payments agent). When the agent is done, the scheduler reports **complete** and the transition fires.

### Memory split by lifetime

Paprika places the memory types of [[AGAI-L08 - Tools, Memory and Planning|Lecture 8]] ([[Agent Memory]]) in the process.

**Working memory lives only within a transition (short-term).** When a task becomes enabled, the scheduler **instantiates a session** for the agent, dropped when the task ends. More granular tasks mean shorter sessions, which avoids **context rot** (the more tokens in the context, the worse the model recalls them).

**Episodic memory is stored in the marking chain (long-term)**, every marking the instance passed through:

```mermaid
flowchart LR
  I["Instance i1"] -- of version --> V["Version v1"]
  I -- current marking --> M2
  M0 -- next --> M1 -- next --> M2
  M1 -- result of --> F["Firing f1"]
  F -- fires --> T["Transition t1"]
  F -- consumed --> T0["Token τ0"]
  F -- produced --> T1["Token τ1"]
```

The *next* links give a **temporal** history (what happened in which order); *result of*, *consumed* and *produced* give a **causal** one (which firing made this state, from which tokens).

**Semantic memory is attached to token data and curated in a knowledge base (long-term)** by users or agents. A token can reference File A; the knowledge graph says File A belongs to R&D and is owned by Bob, whose supervisor is Amy, and a query brings these facts to the agent. It is one source of domain information and does not replace retrieval.

### Traceability through the lowest interface

The question: **can we keep track of the impure side effects produced by agents** (changes outside them: a message sent, a file written) **without compromising on granularity?** The process records which firing **triggered** which agent **action**, and which **side effect** it **produced**.

The key observation: **tools always rely on other tools until they reach the lowest abstraction**, a few **primitive operations** such as network I/O, file I/O and the clock. **If we control that interface, we can track every side effect produced by the agents**, whatever tools they use ([[Tool Calling]]).

> [!example] Notify Amy
> The task Notify(@amy, msg) can be done by a **messaging agent**, whose `notify` runs `lookup(@amy)` then `post(c, msg)`, or an **outreach agent**, whose `broadcast([@amy], msg)` runs `lookup` and `post` per recipient. Either way the same primitive calls happen and the same side effect is recorded: msg appended to Amy's chat. Then the process fires the transition.

**Composition and inter-agent communication can be effect-based** too: one process's send writes a message **effect**, another's wait reads it, and both traces record the step, so hand-offs across process boundaries stay traceable.

### Asynchronous execution

Paprika synchronises the runtime with agent execution through **internal and external transitions**. A task such as Notify is itself a small Petri net (same notation as the primitives: (place), |transition|), and each transition says who fires it:

```
(Message ready ●)
  → |Dispatch: runtime| → (Dispatched)
  → |Accept: agent| → (Running)

(Running) → |Complete: agent| → (Done)

(Running) → |Fail: agent| → (Failed)
  → |Decide retry: runtime| → (Retry?)

(Retry?) yes → |Requeue: runtime|
  → back to (Message ready)

(Retry?) no → |Quarantine: runtime|
  → (Quarantined) → |Flush: agent|
```

**Internal (runtime) transitions** are fired by the runtime itself (dispatch, decide retry, requeue, quarantine). **External transitions** fire when the agent reports an event (accept, complete, fail, flush). The runtime dispatches and then waits, so agents run asynchronously, and failure has a defined path in the model: retry, or quarantine (set the task aside).

### What kind of system Paprika is

Paprika is a **multi-agent system**. On the orchestration dimensions of [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems|Lecture 10]]:

- **Topology: centralised** (the scheduler assigns every task).
- **Flow: parallel** (concurrent branches run at once).
- **Adaptivity: static workflow, instance-wise**: each instance follows a fixed model whose branches (payment ok or not) are predefined, and the model does not change while it runs.

Its agents are **not fully autonomous**: they do the tasks the process hands them. The static workflow and limited autonomy are its limits, raising two questions: **can we introduce adaptivity?** And **can we still use process models to monitor autonomous agents?**

## Adaptive multi-agent systems

### Why adapt

- **Goals change.** Objectives can be time-sensitive: in the game Overcooked, a new recipe arrives and the kitchen reorganises.
- **Values change.** A for-profit organisation may uphold secondary values (sustainability, fairness) while aiming for utility (profit).
- **Norms change.** The EU AI Act prohibits inferring emotions from biometric data in education and workplaces, so a tutoring process that reads frustration from a webcam must become one where the student asks for help and a teacher approves the hint.
- **The environment changes.** A warehouse robot goes offline; through A2A discovery ([[Agent2Agent Protocol (A2A)]]) a packing cart and a dock tug take over. **Processes should outlive the agents enacting them and infrastructural issues** when possible.

The four affect each other. An organisation has **limited control over some, and others are exogenous constraints** (imposed from outside). (A likely reading: it sets its goals and values itself, has limited control over norms, and faces the environment as an exogenous constraint.)

### What to adapt

Continuing the API cost monitoring example:

- **The process model.** With autonomous agents, it should stay a **descriptive model** matching realistic scenarios: what agents actually do.
- **The agent population.** Agents' **capabilities** make them more or less suitable for a job. A **control plane agent** (it operates the infrastructure and can stop services) is added and takes over Stop service.
- **Responsibility assignment.** **Responsibilities should be commensurate to the capabilities of the agents**, so the duty "if high impact, eventually stop service" moves from the billing agent to the control plane agent. (Added here: a duty held by an agent that cannot carry it out can only be violated.)

## What to be able to answer

- The three control problems, agency as a spectrum, autonomy as a design parameter, meta-harnessing, what processes give an organisation.
- Petri net places, transitions, tokens, markings and the firing rule; the four primitives; building a reachability graph, why it is an LTS, how concurrency shows; design-time analysis.
- Normative control and duties; the API cost monitoring violation, its fix, and how design-time analysis finds it.
- Conformance checking moves; normative monitoring ex-ante and ex-post.
- Paprika's scheduler, memory components and context rot, traceability through primitive operations, internal and external transitions, its orchestration dimensions.
- Why a multi-agent system adapts and what it adapts.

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
> (d) Checking properties of the process on its reachability graph before anything runs: for example whether a state is reachable where nothing can fire while a duty is still open.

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
> (a) Conformance checking uses a process model to identify deviations from expected behaviour in an event log, by aligning each trace with a run of the model. Compose appears in both (match). Preview appears only in the log, where the model does not allow it (log-only move). Notify appears in both (match). Pin is required by the model but never happened (model-only move).
>
> (b) Normative monitoring uses the process model to explore the operational space and detect states that are undesirable under the norms. With a duty to deploy a service, a VM is allocated from fixed capacity. Deploying meets the duty. Releasing the VM leaves the duty active with no capacity and no replacement, so the duty becomes impossible. Ex-ante monitoring finds this at design time by exploring the reachable states of the model; ex-post monitoring checks observed execution traces of what the agents actually did.

> [!exam]- (a) Describe the three memory components of Paprika and where each is stored. (b) Why do more granular tasks help? (c) Why can Paprika track every side effect its agents produce, whatever tools they use? Illustrate with the task Notify(@amy, msg), which a messaging agent and an outreach agent could both perform.
> **Key points:** working memory lives only within a transition, a session instantiated when the task becomes enabled (short-term); episodic memory in the marking chain (long-term); semantic memory attached to token data and curated in a knowledge base (long-term); granular tasks keep sessions short and avoid context rot; tools rely on other tools down to the lowest abstraction, so controlling the primitive interface catches every side effect; notify and broadcast both reduce to lookup and post.
>
> (a) **Working memory** lives only within a transition: when a task becomes enabled, the scheduler instantiates a session for the agent, and its context exists only for that task (short-term). **Episodic memory** is the marking chain: every marking the instance passed through, linked in time order and to the firings and tokens that caused each one (long-term). **Semantic memory** is attached to token data and curated by users or agents in a knowledge base (long-term): a token references File A, which belongs to R&D and is owned by Bob, whose supervisor is Amy, and a graph query brings these facts to the task.
>
> (b) Each task gets a fresh, short session, so the context never grows long. That avoids context rot: the more tokens in the context, the worse the model recalls information from it.
>
> (c) Task-level tools always rely on other tools until they reach the lowest abstraction: network I/O, file I/O, the clock. If the runtime controls that interface, every side effect passes through it and can be recorded, linked to the agent action and the firing that triggered it. For Notify(@amy, msg), the messaging agent's `notify` calls `lookup(@amy)` and `post(c, msg)`; the outreach agent's `broadcast([@amy], msg)` calls the same two operations for each recipient. Either way the same primitive calls happen and the same side effect is recorded: msg is appended to Amy's chat history.

> [!exam]- (a) Place Paprika on the three orchestration dimensions (topology, flow, adaptivity) and state its two limits. (b) Give the four reasons why a multi-agent system needs to adapt, with an example of each. (c) What three things can be adapted?
> **Key points:** centralised (scheduler), parallel task execution, instance-wise static workflow; limits: static workflow, agents not fully autonomous; goals (new recipe in Overcooked), values (secondary values such as sustainability), norms (EU AI Act ban on emotion inference in schools and workplaces), environment (offline warehouse robot replaced via A2A discovery); process model (descriptive, kept realistic), agent population (capabilities), responsibility assignment (commensurate with capabilities).
>
> (a) Topology: centralised, since the scheduler assigns every task. Flow: parallel, since concurrent branches of the process run at once. Adaptivity: static per instance, since each instance follows a fixed model whose branches (payment ok or not ok) are predefined paths. Its limits are that static workflow and that its agents are not fully autonomous: they perform the tasks the process hands them.
>
> (b) **Goals** change: objectives can be time-sensitive, as when a new recipe arrives in Overcooked. **Values** change: a for-profit organisation may uphold secondary values such as sustainability or fairness while aiming for profit. **Norms** change: the EU AI Act prohibits inferring emotions from biometric data in education and workplaces, so a tutoring process that reads frustration from a webcam must become one where the student asks for help and a teacher approves the hint. The **environment** changes: a warehouse robot goes offline, and through A2A discovery a packing cart and a dock tug take over; processes should outlive the agents enacting them.
>
> (c) The **process model**, which for autonomous agents should stay a descriptive model matching realistic scenarios; the **agent population**, since agents' capabilities make them more or less suitable for a job; and the **responsibility assignment**, since responsibilities should be commensurate with capabilities.

> [!exam]- Multiple choice (one answer). In conformance checking, a step that the process model requires but that never appears in the event log is a:
> **Key points:** model-only move; log-only is the reverse; a match appears in both; a stuck marking is a property of the reachability graph.
>
> (a) Log-only move (b) Model-only move (c) Match (d) Stuck marking
>
> **Answer: (b).** A log-only move is an event that happened but the model does not allow there, a match appears in both, and a stuck marking (nothing can fire any more) is found in the reachability graph, not in an alignment.

> [!exam]- Multiple selection (select all that apply). Which statements about Paprika are correct?
> **Key points:** centralised topology and parallel execution; working memory lives only within a transition; episodic memory is the marking chain; workflow is static per instance.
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

> [!card]- Why is multi-agent orchestration a meta-harnessing problem?
> An orchestrator harnesses several harnessed agents, through scheduling, events, policies and capabilities.

> [!card]- Name the three things seeing work as processes gives an organisation.
> Distributed management, inter-organisational interfaces, social simulation.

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

> [!card]- How is a duty "eventually X" found violated on a reachability graph?
> A reachable marking has no outgoing edges and X never happened on the way.

> [!card]- In the API cost monitoring example, why is the billing agent's duty violated?
> Produce report takes the database lock and never returns it, so Stop service never fires.

> [!card]- In the original API cost monitoring net with high impact, why is some duty always violated?
> Whichever agent takes the lock first never returns it, so the other's duty can never be met.

> [!card]- Why does returning the database lock fix the API cost monitoring net?
> Whichever agent goes first then frees the lock for the other, so both duties can be met.

> [!card]- What does conformance checking compare?
> An event log with a process model, to find deviations from expected behaviour.

> [!card]- What is a step that happened in the log but the model does not allow there called?
> A log-only move.

> [!card]- What is a model-only move in an alignment?
> A step the model requires that never happened in the log.

> [!card]- What distinguishes ex-ante from ex-post normative monitoring?
> Ex-ante explores reachable states at design time; ex-post checks observed execution traces.

> [!card]- Why does releasing the VM before deployment make the duty to deploy impossible?
> The duty still holds, but no capacity remains to deploy the service.

> [!card]- In Paprika, what does the scheduler do?
> Announces enabled tasks to suitable agents and reports their completion back to the process.

> [!card]- Why do more granular tasks help LLM agents in Paprika?
> Shorter sessions avoid context rot.

> [!card]- Why does Paprika's marking chain give a causal model of the history?
> Each marking links to the firing and the tokens it consumed and produced.

> [!card]- How can Paprika track every side effect agents produce?
> By controlling the lowest tool interface, the primitive operations every tool relies on.

> [!card]- What is the difference between internal and external transitions in Paprika?
> Internal ones are fired by the runtime; external ones fire on agent events.

> [!card]- Where is Paprika on the three orchestration dimensions?
> Centralised topology, parallel execution, static workflow per instance.

> [!card]- Name the four reasons a multi-agent system has to adapt.
> Goals, values, norms and the environment change.

> [!card]- What should responsibilities of agents be commensurate with?
> Their capabilities.

> [!card]- Why should a duty move to an agent that can carry it out?
> A duty held by an agent that cannot perform it can only be violated.

> [!card]- True or false: A Petri net transition is enabled as soon as one of its input places holds a token.
> **False.** Every input place must hold a token.

> [!card]- True or false: In Paprika, episodic memory lives only within a single transition.
> **False.** Working memory does; episodic memory is the long-term marking chain.

> [!card]- True or false: Normative monitoring can only be done on observed execution traces.
> **False.** It can also be done ex-ante, on the model's reachable states at design time.

> [!card]- Multiple selection: which are Petri net primitives for control flow and concurrency? (a) Chain (b) Synchronisation (c) Parallelisation (d) Selection (e) Retrieval
> (a), (b), (c), (d). Retrieval is not a Petri net primitive.

> [!card]- Multiple selection: what can be adapted in a multi-agent system? (a) Process model (b) Agent population (c) Responsibility assignment (d) The EU AI Act
> (a), (b), (c). A change in norms, such as the AI Act, is a reason to adapt.


## Links

- **Course:** [[AGAI - Overview|Course overview]]
- **Related lectures:** [[AGAI-L13a - Coding Agents]] (the first part of Lecture 13), [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems]] (harnesses, orchestration dimensions, MCP, A2A), [[AGAI-L11 - Agentic AI Evaluation]] (Cemri et al.'s failure taxonomy), [[AGAI-L08 - Tools, Memory and Planning]] (memory types, context rot), [[AGAI-L09 - Agentic Retrieval]] (retrieval), [[AGAI-L06b - What Would Make a Chatbot an Agent]] (when a system counts as an agent)
- **Concepts:** [[Petri Net]], [[Conformance Checking]], [[Multi-Agent System]], [[Agent Harness]], [[Agent Memory]], [[LLM Agent]], [[Tool Calling]], [[Agent2Agent Protocol (A2A)]]
- **Source:** Agentic Artificial Intelligence, Lecture 13 part 2, "Governance of Agentic Processes for Transparent Organisational Automation", guest lecture by Andrea Marino, UvA, 8 December 2026.
- **Works cited:** M. Li et al., "NeedleBench: Evaluating LLM retrieval and reasoning across varying information densities", arXiv:2407.11963 (2024). M. Cemri et al., "Why do multi-agent LLM systems fail?", arXiv:2503.13657 (2025). E. Miehling et al., "Agentic AI needs a systems theory", arXiv:2503.00237 (2025). W. van der Aalst and B. van Dongen, "Discovering Petri nets from event logs", Lecture Notes in Computer Science (2013). M. Grootendorst and J. Alammar, *An Illustrated Guide to AI Agents* (O'Reilly, 2026).
