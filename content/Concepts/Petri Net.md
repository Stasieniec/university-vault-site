---
type: concept
aliases: [Petri nets, Petri net, reachability graph, reachability graphs, labelled transition system, LTS]
course: [AGAI]
tags: [agents, processes, governance]
status: complete
---

# Petri Net

## Definition

> [!definition] Petri net
> A graphical notation and formal semantics for process execution. **Places** hold **tokens**; the distribution of tokens is the **marking**, the state of the process. A **transition** is enabled when every input place holds a token; **firing** it consumes one token from each input place and produces one in each output place. Petri nets support the fundamental primitives of **control flow** and **concurrency**.

> [!definition] Reachability graph
> The graph of all markings reachable from the initial marking, with an edge labelled $t$ from $M$ to $M'$ when firing $t$ in $M$ gives $M'$. It is a **labelled transition system (LTS)**, on which static **design-time analysis** can be performed.

## Intuition

> [!intuition] Tokens as "work waiting here"
> Think of each place as a tray and each token as a piece of work in it. An activity (transition) can start only when every tray it reads from has work in it; when it finishes, it takes that work and puts results in its output trays. The whole process state is just where the tokens are, so "what can happen next" is always a precise question.

## Mathematical Formulation

(Standard formulation, added to the course material.)

$$N = (P, T, F), \qquad F \subseteq (P \times T) \cup (T \times P)$$

$$M : P \to \mathbb{N}, \qquad t \text{ enabled in } M \iff M(p) \ge 1 \ \ \forall p \in {}^\bullet t$$

$$M' = M - {}^\bullet t + t^\bullet$$

where:
- $P$: places; $T$: transitions; $F$: arcs (only place to transition or transition to place);
- $M$: the marking, the number of tokens in each place;
- ${}^\bullet t$: the input places of $t$; $t^\bullet$: its output places;
- $M'$: the marking after firing $t$.

## Key Properties / Variants

- **Four primitives:** chain (sequence), synchronisation (one transition waits for tokens from two places), parallelisation (one transition starts two branches), selection (two transitions compete for one token, firing one disables the other).
- **Concurrency in the reachability graph:** two independent transitions form a diamond, firing in either order to the same marking. From $\{p_0\}$, $t_0$ gives $\{p_1, p_2\}$, then $t_1$ and $t_2$ in either order reach $\emptyset$.
- **Design-time analysis:** search the reachability graph for undesirable states before running. (Added here: how it would catch the API cost monitoring problem of AGAI-L13b. A duty "eventually X" is violated when a reachable marking has no outgoing edges and X never happened on the way; there, whichever agent takes the never-returned database lock first leaves the other agent's duty open in a stuck marking.)
- **Normative control:** policies attached to the execution model decide at runtime whether a transition may fire; if a policy fails, the transition is rejected.
- **Tokens can carry data:** in Paprika a token holds data such as (@amy, msg) and references to knowledge-base entries; the chain of markings serves as the process's episodic memory.
- **Process discovery:** a Petri net can be discovered from an event log of traces (van der Aalst); checking a log against the net is [[Conformance Checking]].

## Connections

- Checked against event logs by: [[Conformance Checking]]
- Used to orchestrate a: [[Multi-Agent System]] of [[LLM Agent|LLM agents]], one level above each [[Agent Harness]]
- Per-transition sessions keep each agent's [[Agent Memory|working memory]] short, avoiding context rot

## Appears In

- [[AGAI-L13b - Governance of Agentic Processes]]
