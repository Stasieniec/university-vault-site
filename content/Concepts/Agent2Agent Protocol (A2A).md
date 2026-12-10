---
type: concept
aliases: [A2A, Agent2Agent, Agent2Agent protocol, Agent-to-Agent protocol, Agent Card, A2A protocol]
course: [AGAI]
tags: [agents, multi-agent, protocols]
status: complete
---

# Agent2Agent Protocol (A2A)

## Definition

> [!definition] Agent2Agent protocol (A2A)
> **A2A** is an **open standard that enables communication between independently developed AI agents**, proposed by Google in early 2025 and donated to the Linux Foundation. Agents publish an **Agent Card** describing their skills, discover each other, authenticate, and exchange **tasks** whose results come back as **artifacts**.

## Intuition

> [!intuition] A shared language for agents from different companies
> Agents were becoming capable, but agents built by different vendors, frameworks and organisations had no common way to talk. A2A is to agent-to-agent communication what MCP is to tools. A procurement agent at one company that needs 20 laptops finds a supplier's sales agent through its public card, learns what it can do, proves who it is, and sends it the request; the supplier's agent does the work on its own side and returns a quote. The client never sees the remote agent's reasoning or code: the other agent is opaque.

The steps of that exchange: **get the address** (which agent to contact, and where), **expose** (the supplier publishes its card), **discover** (fetch and read the card), **authenticate** (for example with an OAuth token), **communicate and execute**.

```mermaid
sequenceDiagram
  participant C as Client agent
  participant R as Remote agent
  C->>R: GET /.well-known/agent-card.json
  R-->>C: Agent Card
  C->>R: authenticate (e.g. OAuth 2.0)
  C->>R: task "Book a train ticket to Brussels"
  Note over R: works privately
  R-->>C: status completed, with the content
```

## Key Properties / Variants

- **Agent Card:** a machine-readable JSON document describing an agent, its capabilities, its communication endpoint and its security requirements, served at a well-known URL (`/.well-known/agent-card.json`; older versions of A2A use `/.well-known/agent.json`). Reading the card is how a client finds out what a remote agent can do: it cannot see the agent's code or prompt, and `tools/list` is MCP's discovery method, not A2A's.
- **Skills:** the specific capabilities an agent offers to other agents (id, name, description, tags, examples, input and output modes).
- **Task:** a unit of work requested from an agent, with task states that include *submitted, working, input-required, completed, failed, canceled, rejected*. **Input-required** lets the remote agent ask a question that the client answers inside the same task (Lab 4); **rejected** means it declined the task (A2A specification).
- **Artifact:** a structured output produced while performing a task (a document, a file, results).
- **Advantages:** agents discover each other and their capabilities, exchange unstructured information, and hold multi-turn conversations.
- **Server side:** implement the agent's logic, define its skills and card, configure inbound authentication (which tokens it accepts), start listening on a port.
- **A2A and MCP:** MCP connects an agent to its tools ("vertical", one call, one result); A2A connects agents to peer agents ("horizontal", tasks with states and artifacts over several turns). One agent typically uses both.

## Connections

- Communication layer of a: [[Multi-Agent System]] of [[LLM Agent|LLM agents]]
- Counterpart for tools: [[Model Context Protocol (MCP)]]
- Used from the: [[Agent Harness]]

## Appears In

- [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems]]
