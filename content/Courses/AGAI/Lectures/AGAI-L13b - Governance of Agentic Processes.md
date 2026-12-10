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
> How do you keep a system of many LLM agents auditable and under control? Agents drift as their context changes, pick up group biases when they talk freely, and fail at hand-offs. Andrea Marino's (UvA) answer: describe the organisation's work as **processes**, and let the process model decide which agent does what and when.
>
> A [[Petri Net|Petri net]] is such a model with a precise meaning: it says which tasks happen in which order and which can run at the same time. Before anything runs, you can search all its reachable states for ones where a duty can no longer be met; afterwards, you can compare what agents actually did with the model ([[Conformance Checking|conformance checking]]). **Paprika** runs LLM agents inside a Petri net: a scheduler hands each enabled task to a suitable agent and records everything that happens.
>
> On the final, risks and governance gets two multiple-choice questions, and the mock's two are both on the [[AGAI-Reading - Hugging Face Incident|Hugging Face incident]]. A question on this lecture would be on the problem, the idea of governing agents with process models, what a Petri net and conformance checking are, and what Paprika does.

## Why multi-agent systems need governance

Agents' actions need to be traceable. Three things make LLM agents hard to control:

- **Local intentionality.** An agent's alignment (acting as its principal intends) does not stay consistent as its context changes.
- **Collective bias.** When agents communicate without structure, a bias can emerge in the group that no single agent was given.
- **Coordination entropy.** Natural-language communication and **hand-offs** (one agent passing work to another) often produce errors and failures.

> [!definition] The aim of governance
> For a **socially sustainable** deployment of artificial [[Multi-Agent System|multi-agent systems]], particularly for **auditability and control**, we want to **map agent responsibilities onto a traceable organisational design**.

### Autonomy as a design parameter

The same job, handling an incoming order, can be given to one agent that decides everything (coarse), to a swarm of agents that talk freely (a payments agent and a shipment agent), or to a workflow that fixes the order of tasks (check payment and prepare shipment, then handle delivery). The coarser the design, the more is left to the agents' judgement. **How much autonomy agents get should be a deliberate choice.** The tools below are for the fine end.

## Orchestration is a meta-harnessing problem

One agent is a **harnessing** problem ([[Agent Harness]]): memory, tools and planning are built around an LLM. Several agents make it **meta-harnessing**: an **orchestrator**, a harness for harnesses, schedules them, using events, policies and the capabilities of each agent. Marino's orchestration is **process-oriented**: an organisation's work is a collection of **processes**, and each case (one order, one request) leaves a **trace**, the sequence of activities performed for it. Logs of traces are where conformance checking starts.

## Petri nets: processes with precise semantics

A [[Petri Net|Petri net]] is a drawing of a process with a precise meaning: from it you can say exactly which steps can happen next. It covers **control flow** (what happens after what) and **concurrency** (what can happen at the same time).

- **Places** (circles): conditions, such as "payment checked".
- **Transitions** (bars or boxes): activities, such as "Check payment".
- **Arcs** join places to transitions and transitions to places.
- **Tokens** (dots) sit in places. Where the tokens are, the **marking**, is the state of the process.

A transition is **enabled** only when every one of its input places holds a token. When it **fires**, it takes one token from each input place and puts one in each output place, which gives the next marking.

> [!definition] Petri net
> A graphical notation and formal semantics for process execution, supporting the fundamental primitives of control flow and concurrency. A transition is **enabled** when every input place holds a token; **firing** it consumes one token from each input place and produces one in each output place.

The four primitives: **chain** (one transition moves the token on: a sequence), **synchronisation** (one transition needs tokens from two places, so it waits for both), **parallelisation** (one transition puts tokens in two places, starting two branches at once) and **selection** (two transitions compete for one token, so firing one disables the other).

### Reachability graphs and design-time analysis

The **reachability graph** has every marking reachable from the starting one as a node, and an edge for each firing, labelled with the transition that fired (so it is a labelled transition system). Checking properties on it before the system runs is **design-time analysis**. Concurrency shows as a diamond: two transitions that do not compete for tokens fire in either order and reach the same marking.

## Norms attached to the process

**Normative control** attaches policies to transitions: when a guarded transition is about to fire, its policy is checked, and if it fails, the transition is rejected. Norms can also be **duties** of agents, such as "eventually produce the report". Process models let you search for states where a norm breaks. In the note's reading, a duty is about whole runs, so it is checked on the reachability graph: "eventually X" is violated if a reachable marking lets nothing fire any more and X never happened on the way.

## Worked example: API cost monitoring

A report agent must eventually produce a report; a billing agent must stop the service if the API cost has high impact. Both Produce report and Stop service need a shared **database lock** (a place with one token), and nothing puts the lock back. With high impact, whichever goes first keeps the lock, and the other agent's duty can never be met. Design-time analysis finds both stuck markings in the reachability graph before any agent runs. **The fix: return the lock** after each agent finishes.

## Checking behaviour against the model

### Conformance checking

[[Conformance Checking|Conformance checking]] finds **deviations from expected behaviour**: it compares an **event log** (what actually happened, case by case) with the process model, by **aligning** each trace with a run of the model.

> [!example] Aligning a trace
> Model: Compose → Notify → Pin. Logged case: Compose → Preview → Notify. Compose and Notify are **matches**. Preview happened but the model does not allow it there: a **log-only move**. Pin is required by the model but never happened: a **model-only move**.

> [!definition] Conformance checking
> Using a process model to identify deviations from expected behaviour in an event log. An alignment pairs each trace with a run of the model; steps are **matches** (both), **log-only moves** (happened, but not allowed by the model) or **model-only moves** (required by the model, but missing from the log).

### Normative monitoring, ex-ante and ex-post

The same models let you look for states that are undesirable under the norms. Example: a duty to deploy a service on a virtual machine from fixed capacity; releasing the machine before deploying leaves the duty active but **impossible**. This can be done **ex-ante** (at design time, on the model's reachable states) or **ex-post** (on observed execution traces of what agents actually did).

## Paprika: agents inside a process

**Paprika** is Marino's framework for multi-agent orchestration:

```mermaid
flowchart LR
  PM["Process model"] -- "task enabled" --> S["Scheduler"]
  S -- announce --> AR["Agent repository"]
  AR -- complete --> S
  S -- "transition fires" --> PM
```

The **process model** is a Petri net whose transitions are tasks. When a task becomes enabled, the **scheduler** announces it to an agent in the **agent repository** with the needed capabilities (Check payment to the payments agent). When the agent is done, the transition fires and the process moves on.

### Memory split by lifetime

- **Working memory** lives only within one transition: a fresh session for each task, dropped when it ends. The more granular the tasks, the shorter the sessions, and short sessions avoid **context rot** (the longer the context, the worse the model recalls it).
- **Episodic memory** is the chain of markings the process passed through, with the firings that caused each one (long-term).
- **Semantic memory** is attached to token data and kept in a knowledge base (long-term).

### Traceability through the lowest interface

Tools always rely on other tools until they reach a few **primitive operations**: network I/O, file I/O, the clock. **If the runtime controls that interface, it can track every side effect the agents produce**, whatever tools they use ([[Tool Calling]]). Notifying Amy through a messaging tool or a broadcast tool ends in the same primitive calls, so the same side effect is recorded.

### What kind of system Paprika is

A **multi-agent system** with a **centralised** topology (the scheduler assigns every task), **parallel** execution (concurrent branches run at once) and a **static workflow per instance** (each run follows a fixed model). Its agents are **not fully autonomous**: they do the tasks the process hands them.

## Adaptive multi-agent systems

Organisations have to adapt because **goals, values, norms and the environment change** (a new law such as the EU AI Act, a robot that goes offline). What can be adapted: the **process model** (for autonomous agents it should describe what they realistically do), the **agent population**, and the **responsibility assignment**, since **responsibilities should be commensurate with the capabilities of the agents**.

## What to be able to answer

- The three control problems and the aim of governance: responsibilities mapped onto a traceable organisational design.
- Petri net places, transitions, tokens, markings, the firing rule and the four primitives; what a reachability graph and design-time analysis are.
- Conformance checking and its three kinds of step; ex-ante against ex-post monitoring.
- Paprika's scheduler, its memory split, traceability through primitive operations, and its orchestration dimensions.

## Exam questions

> [!exam]- Multiple selection (select all that apply). Which statements about Petri nets are correct?
> (a) A transition is enabled when every one of its input places holds a token. (b) Firing a transition consumes one token from each input place and produces one in each output place. (c) A transition is enabled as soon as one of its input places holds a token. (d) The marking, the distribution of tokens over places, is the state of the process. (e) In a selection, both competing transitions fire, each with a copy of the token.
>
> **Key points:** (a), (b), (d); enabling needs every input place; in a selection, firing one transition disables the other.
>
> **Answer: (a), (b), (d).** (c) False: every input place must hold a token, which is why synchronisation waits. (e) False: the two transitions compete for one token, so firing one disables the other.

> [!exam]- Multiple choice (one answer). In conformance checking, a step that the process model requires but that never appears in the event log is a:
> (a) Log-only move (b) Model-only move (c) Match (d) Stuck marking
>
> **Key points:** (b); log-only is the reverse; a match appears in both; a stuck marking belongs to the reachability graph.
>
> **Answer: (b).** A log-only move is an event that happened where the model does not allow it, a match appears in both, and a stuck marking (nothing can fire any more) is found in the reachability graph, outside any alignment.

> [!exam]- Multiple selection (select all that apply). Which statements about governing LLM agents with process models, as in Paprika, are correct?
> (a) A scheduler announces each enabled task to an agent with the needed capabilities. (b) An agent's working memory lasts for the whole process instance. (c) Controlling the primitive operations that all tools rely on lets the runtime track every side effect. (d) The agents are trained with reinforcement learning to follow the process. (e) Design-time analysis can find states where a duty can no longer be met before any agent runs.
>
> **Key points:** (a), (c), (e); working memory lives only within one transition; no training is involved.
>
> **Answer: (a), (c), (e).** (b) False: working memory lives only within one transition, which avoids context rot. (d) False: the process model hands LLM agents their tasks; nothing is trained.

> [!exam]- Multiple choice (one answer). What does Marino propose as the aim of governing a multi-agent system?
> (a) Give every agent full autonomy, so it can adapt to any situation. (b) Map agent responsibilities onto a traceable organisational design, for auditability and control. (c) Replace all agents with one agent that decides everything. (d) Let agents agree on norms among themselves through free conversation.
>
> **Key points:** (b); auditability and control through a traceable design.
>
> **Answer: (b).** (a) and (c) skip the design choice of how much autonomy to give. (d) is the unstructured communication that produces collective bias.

## Flashcards

> [!card]- What is local intentionality as a problem of LLM agents?
> An agent's alignment does not stay consistent as its context changes.

> [!card]- What is collective bias in multi-agent systems?
> A bias emerging in a freely communicating group that no single agent was given.

> [!card]- What is coordination entropy in multi-agent systems?
> Natural-language communication and hand-offs between agents often produce errors and failures.

> [!card]- What is the aim of governing a multi-agent system, according to Marino?
> Map agent responsibilities onto a traceable organisational design, for auditability and control.

> [!card]- Why is multi-agent orchestration a meta-harnessing problem?
> An orchestrator schedules several agents, each already built around its own harness.

> [!card]- What is the marking of a Petri net?
> The distribution of tokens over its places: the current state.

> [!card]- When is a Petri net transition enabled?
> When every one of its input places holds a token.

> [!card]- What happens when a Petri net transition fires?
> It consumes a token from each input place and produces one in each output place.

> [!card]- How does selection work in a Petri net?
> Two transitions compete for one token; firing one disables the other.

> [!card]- What is design-time analysis of a process?
> Checking properties on the reachability graph before the system runs.

> [!card]- In the API cost monitoring net with high impact, why is some duty always violated?
> Whichever agent takes the lock first never returns it, so the other's duty cannot be met.

> [!card]- What is the graph of all markings reachable from the starting marking called?
> The reachability graph.

> [!card]- What does conformance checking compare?
> An event log with a process model, to find deviations from expected behaviour.

> [!card]- How does conformance checking show that an agent skipped a required step?
> Aligning its trace with the model gives a model-only move.

> [!card]- What is a step that happened in the log but the model does not allow there called?
> A log-only move.

> [!card]- What distinguishes ex-ante from ex-post normative monitoring?
> Ex-ante explores reachable states at design time; ex-post checks observed execution traces.

> [!card]- What does Paprika's scheduler do?
> Announces each enabled task to a suitable agent; the transition fires when it completes.

> [!card]- Why does Paprika give each task a fresh, short session?
> Short contexts avoid context rot.

> [!card]- How can Paprika track every side effect agents produce?
> By controlling the primitive operations (network, file, clock) every tool relies on.

> [!card]- True or false: a Petri net transition is enabled as soon as one of its input places holds a token.
> **False.** Every input place must hold a token.

> [!card]- True or false: normative monitoring can only be done on observed execution traces.
> **False.** It can also be done ex-ante, on the model's reachable states.

> [!card]- True or false: in Paprika, working memory lives only within one transition.
> **True.** Each task gets a session that is dropped when it ends.

> [!card]- Multiple selection: which describe Paprika? (a) Centralised scheduler (b) Fully autonomous agents (c) Parallel execution (d) Agents trained with RL
> (a), (c). Agents do the tasks the process hands them; nothing is trained.


## Links

- **Course:** [[AGAI - Overview|Course overview]]
- **Related lectures:** [[AGAI-L13a - Coding Agents]] (the first part of Lecture 13), [[AGAI-Reading - Hugging Face Incident]] (the other source for risks and governance), [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems]] (harnesses, orchestration dimensions, MCP, A2A), [[AGAI-L11 - Agentic AI Evaluation]] (Cemri et al.'s failure taxonomy), [[AGAI-L08 - Tools, Memory and Planning]] (memory types, context rot), [[AGAI-L09 - Agentic Retrieval]] (retrieval), [[AGAI-L06b - What Would Make a Chatbot an Agent]] (when a system counts as an agent)
- **Concepts:** [[Petri Net]], [[Conformance Checking]], [[Multi-Agent System]], [[Agent Harness]], [[Agent Memory]], [[LLM Agent]], [[Tool Calling]], [[Agent2Agent Protocol (A2A)]]
- **Source:** Agentic Artificial Intelligence, Lecture 13 part 2, "Governance of Agentic Processes for Transparent Organisational Automation", guest lecture by Andrea Marino, UvA, 8 December 2026.
- **Works cited:** M. Li et al., "NeedleBench: Evaluating LLM retrieval and reasoning across varying information densities", arXiv:2407.11963 (2024). M. Cemri et al., "Why do multi-agent LLM systems fail?", arXiv:2503.13657 (2025). E. Miehling et al., "Agentic AI needs a systems theory", arXiv:2503.00237 (2025). W. van der Aalst and B. van Dongen, "Discovering Petri nets from event logs", Lecture Notes in Computer Science (2013). M. Grootendorst and J. Alammar, *An Illustrated Guide to AI Agents* (O'Reilly, 2026).
