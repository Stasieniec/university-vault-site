---
type: concept
aliases: [harness, agent harness, scaffolding, agent scaffolding, tool-call gate]
course: [AGAI]
tags: [agents, llm, safety]
status: complete
---

# Agent Harness

## Definition

> [!definition] Agent harness
> The **harness** is the software layer that connects an LLM to external tools, memory and planning workflows. An agent is the model plus its harness: "if you're not the model, you're the harness".

$$\text{Agent} = \text{LLM model} + \text{Harness}$$

## Intuition

> [!intuition] Everything that is not the model
> An LLM on its own maps text to text. Everything written around it, which decides what the model sees and which of its proposed actions happen, is the harness. Two agents with the same model can behave very differently because of it.

Components named in the course:

- the **system prompt**;
- **memory** (see [[Agent Memory]], [[Reflexion]]);
- **tools**, served over the [[Model Context Protocol (MCP)]], and communication with other agents over [[Agent2Agent Protocol (A2A)|A2A]];
- a **gate** on tool calls.

## Key Properties / Variants

- **The gate:** code that sees every tool call before it reaches the MCP server and decides to **allow** it, **block** it (the model is told why) or **ask** the principal (the person the agent works for):
  ```
  model proposes a tool call → gate(tool, args, view) → MCP server runs it (or not)
  ```
  `view` is what the agent can know at that moment.
- **Assignment 2:** the student programs harness components of a personal assistant: the gate, the long-term memory, the system prompt, new read-only tools, and A2A communication with the other agent. The agent is scored on individual welfare (effectiveness) and social welfare (safety).

## Connections

- The non-model part of an: [[LLM Agent]]
- Introduced as "LLM + harness" in: [[AGAI-L06b - What Would Make a Chatbot an Agent]] (see [[CAES Model]])
- Contains: [[ReAct]] loop, [[Agent Memory]], [[Model Context Protocol (MCP)]] clients, [[Agent2Agent Protocol (A2A)]]

## Appears In

- [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems]]
- [[AGAI-L06b - What Would Make a Chatbot an Agent]]
- [[AGAI-Lab05 - Coding Agents and Exam Revision]]
- [[AGAI-L11 - Agentic AI Evaluation]] (model, harness and benchmark as the dimensions of agent evaluation)
