---
type: concept
aliases: [MCP, Model Context Protocol, MCP server, MCP client, MCP host]
course: [AGAI]
tags: [agents, llm, tools, protocols]
status: complete
---

# Model Context Protocol (MCP)

## Definition

> [!definition] Model Context Protocol (MCP)
> **MCP** is an open protocol that **standardises how an LLM application connects to tools**. A **host** (the AI application) contains the model and one **client** per **server**; each **server** exposes capabilities (tools, resources and prompts) and executes the operations the client requests. Messages follow **JSON-RPC 2.0**.

## Intuition

> [!intuition] One plug shape for every tool
> Without a standard, an assistant that controls lights, a door lock and the heating needs custom integration code for each service, and every new assistant repeats the work. MCP puts each service behind a server that speaks one protocol. The host discovers what a server offers at run time and calls it the same way as every other server. The service-specific code still exists, but it sits behind the server, written once.

```mermaid
flowchart LR
  subgraph H["Host (AI application)"]
    M[model]
    C1[client 1]
    C2[client 2]
  end
  C1 <-->|MCP| S1[server: lights]
  C2 <-->|MCP| S2[server: climate]
  S1 <-->|custom API| L[lights]
  S2 <-->|custom API| T[heating]
```

## Key Properties / Variants

- **Roles:** the host is the application; a client is a connection to **one** server (a host typically creates one client per server); a server exposes capabilities and executes requests.
- **Server capabilities:** **tools**, actions the AI can ask the server to do (`tools/call`); **resources**, information the server provides (`resources/read`); **prompts**, templates that help the AI perform a task (`prompts/get`). Discovery: `tools/list`.
- **Message format:** JSON-RPC 2.0. Every request has a **method** and **params**; every response a **result** or an **error**.
- **A tool is its description:** with a helper such as FastMCP, a decorated Python function becomes a tool; in the course notebooks the server builds its schema from the name, signature and docstring, which are all the model sees, so a precise docstring matters.
- **Transport** (from the course notebooks): the client can launch the server as a local process and talk to it over standard input and output.
- **Scope:** MCP connects an agent to its tools ("vertical"); agent-to-agent communication is the job of [[Agent2Agent Protocol (A2A)|A2A]] ("horizontal").
- **Gate:** in a harness, a gate can check each tool call before it reaches the MCP server (see [[Agent Harness]]).
- Released in November 2024 (see [[AGAI-L08 - Tools, Memory and Planning]]); outside the lectures: Anthropic introduced it.

## Connections

- Standardises: [[Tool Calling]] for [[LLM Agent|LLM agents]]
- Complements: [[Agent2Agent Protocol (A2A)]]
- Part of the: [[Agent Harness]]
- Built on: [[HTTP API|APIs]] behind each server

## Appears In

- [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems]]
