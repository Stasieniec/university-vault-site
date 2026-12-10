---
type: lecture
course: 5204AGAI6Y
week: 4
lecture: 8
date: 2026-11-19
book_sections: []
topics:
  - "[[Agent Memory]]"
  - "[[Tool Calling]]"
  - "[[Toolformer]]"
  - "[[Model Context Protocol (MCP)]]"
  - "[[ReAct]]"
  - "[[LLM Agent]]"
status: complete
---

# AGAI-L08: Tools, Memory and Planning

> [!abstract] In short
> An LLM forgets everything between calls and cannot act on the world. The harness (the code around the model) adds memory, tools and planning. **Memory** is what we put back into the prompt: short-term memory is the current conversation, kept in check by a context management policy (trim or truncate, summarise, structured notes); long-term memory is an external store that the agent writes to and retrieves from across sessions. Choosing what enters the context window is **context engineering**.
>
> **Tools** are functions the agent can call, but the model only writes the *intent* to call one: the application executes it and sends the result back, in a loop. Toolformer trains a model to use tools by itself, without human labels. **MCP** standardises how applications connect to tools: a host, one client per server, and servers that answer `tools/list` and `tools/call`. **Planning** decides what to do in what order; because plans break on unexpected observations, **ReAct** loops Thought, Action, Observation.
>
> Feeds the final's Memory and Tools questions (mock Q5 to Q11, including the MCP calendar open question) and part of Agent loops.

## What memory means for an LLM agent

An LLM has no memory of its own. Each call sees only the messages sent with it, so anything the agent should "remember" has to be put back into the prompt by the code around the model. Memory is something we engineer.

> [!definition] Memory
> Information that can be retained or retrieved to guide decisions.

Four kinds of memory, borrowed from human cognition, each have an agent version:

- **Working memory**: information held while it is being used. In an agent: the chat history continuously fed back to the LLM.
- **Episodic memory**: memory of personally experienced events. In an agent: a record of the actions it took and their outcomes.
- **Semantic memory**: general knowledge and facts, not tied to experience. In an agent: querying an external database, or the knowledge stored in the model's weights.
- **Procedural memory**: how to perform skills. In an agent: knowledge in the weights, or stored experiences such as Claude Code's Auto Memory (Markdown memory files kept across sessions) or lessons learned while debugging.

To classify a stored record, ask what it is about. Take a personal assistant:

- "On 3 March the user asked me to book a flight to Rome; the payment failed because the card had expired." Something that happened, with when, what the agent did and how it turned out: **episodic**.
- "The user lives in Amsterdam." A fact, not tied to any event: **semantic**.
- "Before paying, check that the card has not expired." Know-how for doing a task: **procedural**.
- The messages in the prompt of the current call: **working**.

A coarser split is by time span:

> [!definition] Short-term and long-term memory
> **Short-term memory**: what is kept from the current episode or session (the conversation so far, or a compressed version of it).
> **Long-term memory**: what the agent keeps across episodes or sessions, in an external store, and retrieves when it is relevant.

The running example is [[AGAI-Lab03 - Reasoning, Memory and Tools|Lab 3]]'s **Coin House**: one agent walks a 3 × 3 grid of named rooms (kitchen, study, pantry...), sees only the doors and coin of its current room, and has 16 steps to collect red coins.

## Short-term memory: the growing prompt

The simplest short-term memory adds every new message to the next prompt, so the model rereads the whole conversation on every call. Two problems:

1. **Size.** The history grows with every step and can exceed the **context window** (the maximum number of tokens the model takes as input).
2. **Attention.** Even when everything fits, which information is relevant?

> [!definition] Context rot
> As the number of tokens in the context window increases, the model's ability to accurately recall information from that context decreases.

So more context can mean worse answers.

### Managing what stays in the prompt

A rule for what stays in the prompt is a **context management policy** (or short-term memory policy). There are four.

**Truncation** drops older messages beyond a fixed context or token limit, keeping the most recent part. It is simple, fast, predictable and bounded, but loses information indiscriminately and can remove critical instructions. The system prompt (rules, task, answer format) is the first message, so the oldest, and a policy that keeps the newest messages that fit drops it first. Late in a long episode the agent no longer sees its rules and stops following them. Nothing is summarised or reordered; the oldest part is simply cut.

**Trimming** selectively removes messages or content judged less useful, for example by keeping only N messages. The usual form keeps the system prompt plus the last N steps (or turns), so the instructions always stay and older steps go. It preserves more of what matters, but someone has to decide what is relevant, and a fixed rule still loses relevant older information (a door seen ten steps ago). In this course trimming is the more structured, relevance-based cut, but some references use the two words interchangeably, and a multiple-choice list may give them as one option, "Trim / Truncate".

**Summarisation** asks the LLM to compress the older history into a shorter summary; the prompt carries the summary plus the latest steps. It retains more history per token and handles long histories. But information in the summary can be distorted or omitted, and the LLM can introduce errors.

**Note-taking** (structured notes) extracts important facts, decisions, goals, progress and constraints into a structured, sometimes persistent state. It is more targeted and retrievable. Notes can be written by code (in the Coin House: doors found per room, rooms visited, where coins were seen) or by the agent itself. Either way someone has to decide what to store and when to update it.

| Policy | Main advantage | Main risk |
|---|---|---|
| Truncation | simple, bounded | can drop the instructions |
| Trimming | keeps the instructions | must decide what is relevant |
| Summarisation | more history per token | details lost or distorted |
| Note-taking | targeted, retrievable | must decide what to store |
| Store and retrieval | more than fits, across sessions | outdated or wrong memories |

The last row is long-term memory, next. [[AGAI-Lab03 - Reasoning, Memory and Tools|Lab 3]] compared these policies in the Coin House; its `truncate` lost the system prompt after a few steps.

## Long-term memory: a store outside the model

Long-term memory is the **store and retrieval** policy: save information to an external store (a database) and retrieve the relevant part into the prompt later. Designing it means deciding what to store, when to write, and how to retrieve.

> [!example] Long-term memory in the Coin House
> The agent works in the same house every day. The doors do not change, and red coins almost always appear in the kitchen or the study. Each evening it writes records to an external store: the door map, the rooms where coins were seen, and a short lesson written by the LLM ("look in the kitchen first"). Next morning it retrieves the most similar records into its system prompt and walks straight to the right rooms.

The door map and coin rooms are semantic memory. The lesson sits in two places: the four-type list puts stored lessons under procedural memory, while Lab 3 (and Reflexion, [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems|Lecture 10]]) calls such reflections episodic.

The lab's design choices answer the three questions:

- **When:** write at the end of an episode (a day), retrieve at the start of the next.
- **What:** facts about one thing are **consolidated** into one record that is updated (one door map per house), instead of a new record each day. Records are kept per house in a **namespace**.
- **How:** filter to the current house's namespace, rank the records by similarity to a query, and put the top few into the system prompt.

**Advantages:**
- Continuity across sessions.
- It can store more than fits in the current context.
- If stored externally, it can be updated without retraining the LLM.

**Disadvantages:**
- Retrieved memories may be outdated, or used in the wrong context. In Lab 3 the house is renovated on day 4 (new doors, red coins now in the pantry and laundry), but the agent remembers the old house. And if the store also holds records about another house, retrieval that does not filter by house returns them too.
- Searching for and selecting the relevant memories can fail.

Ways to limit stale memories, from Lab 3: store each fact with the day it was observed and prefer recent ones; let an observation that contradicts a memory delete or flag it; tell the model that memories may be outdated. Each policy forgets something: preferring recent facts, for example, loses long-run patterns.

Retrieving from an external store to inform generation is the idea behind [[Retrieval-Augmented Generation|retrieval-augmented generation (RAG)]], the topic of [[AGAI-L09 - Agentic Retrieval|Lecture 9]].

## Context engineering

All of this is one problem: what goes into the prompt at each step. For a single question, writing a good prompt is **prompt engineering**. An agent runs many turns, and at each one a growing pool could go in: instructions, tool definitions, memory files, the history, tool results.

> [!definition] Context engineering (Anthropic)
> The art and science of curating what will go into the limited context window from that constantly evolving universe of possible information. The aim: "find the smallest set of high-signal tokens that maximize the likelihood of your desired outcome."

Claude Code, Anthropic's coding agent, uses three techniques that match the policies above: **compaction** (a long conversation is summarised and the agent continues from the summary), **structured note-taking** (notes written to an external store and read back when needed) and **persistent .md files** (Auto Memory: Markdown files that survive across sessions, long-term memory).

## Tools: how an agent acts

> [!definition] Tool
> A function that an AI agent can call, for example web search, a calculator, a code interpreter, or an operation over a database.

Reasoning lets an agent think and plan; tools let it **act** and retrieve information. The catch is that an LLM only produces text. It can only *show the intent* to use a tool, by writing something that names a tool and its arguments. Everything else needs human engineering, in five steps (see [[Tool Calling]]):

1. **Tool creation**: implement and document a tool so an LLM can use it.
2. **Tool definition**: make the agent aware of which tools exist.
3. **Tool selection and learning**: how the agent reasons about which tool to use.
4. **Tool calling**: parse the model's tool call and execute it.
5. **Tool output processing**: feed the result back to the LLM as a message.

### Tool creation: the documentation is the interface

A programmer can read a function's code; the LLM never does. It sees only the tool's name, its description and its argument descriptions. So documentation is essential.

> [!example] A good and a bad tool (Lab 3)
> `route_to(room)` has a docstring that says what it does (the shortest route from the current room, using only existing doors), what it does *not* do (it does not move you or use a step), the valid argument values ("e.g. 'pantry' or 'living room'") and what comes back, including the failure case: for an unknown room it returns the list of valid rooms, so the model can correct its call. `rt(r)` runs exactly the same code with no docstring, and the model has to guess all of this.

### Tool definition: telling the model a tool exists

There are three ways to make the model aware of a tool.

**Describe it in the (system) prompt.** The old way:

```text
You have access to the following tools:
1. search_web(query: string)
   Searches the internet for information
```

The model writes its call as free text (for example a JSON object), which our code must find and parse. Every part can go wrong: no JSON, a tool that does not exist, a missing argument.

**Native function (tool) calling.** Define each tool as a **JSON schema** (its name, description, and parameters with their types and descriptions) and pass it to the LLM API as a separate argument (`tools=...`). The model answers with a structured tool-call object instead of free text. Lab 3 used this. The schema of a horoscope tool has `"type": "function"`, `"name": "get_horoscope"`, a `"description"`, and `"parameters"`: a JSON Schema object whose property `sign` is a string with its own description. The model's output, for a weather tool:

```json
"tool_calls": [{
  "id": "call_123",
  "type": "function",
  "function": {
    "name": "get_weather",
    "arguments": "{\"location\":\"Amsterdam\"}"
  }
}]
```

The `arguments` field is a JSON *string*, which the application still has to parse; the `id` lets the application say which call a result answers.

**Protocol-based tool discovery.** Tools are offered through standardised interfaces and external systems, and the agent discovers them at run time. This is what MCP does (below).

### Tool selection and learning: Toolformer

An LLM picks the right tool and arguments in one of two ways: it **infers** them from the tool's name and description (which is why documentation matters), or it is **trained** to be good at tool calling. The influential example of training is [[Toolformer]] (Schick et al.), "Language models can teach themselves to use tools". It builds its own training data in four steps:

1. **Sample API calls.** The language model itself is prompted with a few hand-written examples of how to use a tool, and generates candidate tool calls at positions in existing text where a call seems to fit.
2. **Execute API calls.** Run the candidates with the actual tools and collect their results.
3. **Filter API calls.** Compare the model's loss on predicting the text that follows, with and without the tool result. Keep only the calls that improved its prediction.
4. **Construct a dataset and fine-tune.** Insert the kept calls and results into the training text, and fine-tune the model on it with the ordinary language-modelling objective (predict the next token).

The key is step 3: no human labels which calls are useful. A call is useful if its result makes the following words easier to predict. A calculator call before "...so the total is 1,450 euros" helps; a Wikipedia search before "Hello" does not. That makes the data **self-supervised**: the text supervises itself. People only write the handful of example calls per tool used in step 1. There is no reinforcement learning and no task reward: the only training is fine-tuning on the filtered text.

What the paper (Schick et al., 2023) adds:

- The filter compares the loss with the call *and its result* against the better of no call and the call without its result, so a call is kept only if its result helps.
- At inference the model decides itself when to call which tool: it writes a call, decoding pauses, the tool runs, the result is inserted, and generation continues.
- Findings: tools (calculator, question answering, Wikipedia search, translator, calendar) clearly improved zero-shot results on downstream tasks, often competitive with much larger models such as GPT-3; language modelling was not hurt; tool use only paid off above a certain model size.
- Limitations: no chaining of tools (calls for each tool are sampled independently), no interactive use (browsing search results), sensitivity to wording, and the cost of a call is ignored.

### Tool calling and output processing

Once the model has emitted a tool call, code must execute it. In Lab 3 the core is one line, `str(tools[tool_name](**arguments))`: look up the named function in a dictionary of tools, call it with the parsed arguments, and turn the result into text. Around it, the code checks that the tool exists and that no argument is missing or unknown, and returns any error to the model as the tool result instead of crashing.

The **tool calling flow** (from OpenAI's function-calling guide) has two parties, the **application** (our code) and the **model**:

1. The application sends the model the question and the tools it could call, e.g. `get_weather(location)`.
2. The model replies with a tool call: `get_weather("paris")`.
3. The application executes the function (result: 14 degrees).
4. The application sends a second request: all prior messages plus the tool output. All of them, because the model has no memory between requests.
5. The model gives a final response ("It is currently 14°C in Paris"), or more tool calls, and the loop repeats.

As a loop, native tool calling works like this:

```pseudo
Native tool-calling loop
──────────────────────────────────────────────
messages ← [system prompt, user question]
For step = 1 .. step limit:
  response ← LLM(messages, tools=schemas)
  If response has no tool calls:
    return response.content       // final answer
  messages ← messages + [response]  // the calls
  For each call in response.tool_calls:
    result ← run(call.name, call.arguments)
    messages ← messages + [tool message:
               result, tool_call_id = call.id]
Stop: step limit reached
```

Points that matter:

- **The application executes its own functions;** the model provider only returns the call.
- **Several calls per response:** `tool_calls` is a list, each call with its own `id`.
- **Results go back as tool messages** (role `tool`), linked to their call by the `tool_call_id`; never as a new system prompt.
- **Schemas go with every request,** like the messages, because the model keeps nothing between requests.
- **The loop ends** when the model answers without a tool call, or at a step limit (Lab 3: 30 LLM calls).

## MCP: one standard connection between applications and tools

With $N$ LLM applications and $M$ tools, if every application writes its own integration for every tool, that is $N \times M$ integrations, each with its own authentication and request format (Google Calendar, Slack, Teams, GitHub...).

The [[Model Context Protocol (MCP)|Model Context Protocol (MCP)]] is an open standard for how an LLM connects to tools, called the "USB-C port of AI" (one connector that fits every device). Each tool provider writes one **MCP server**, each application implements MCP once, and any application can use any server: $N + M$ instead of $N \times M$.

MCP's architecture has three components: **host, client and server**.

> [!definition] MCP roles
> - **Host:** the AI application the user talks to (the agent, its harness). It runs the agent loop, calls the LLM (which decides which tool to use) and decides what to execute.
> - **Client:** lives inside the host. A client is a connection to **one** server; the host creates one client per server it connects to.
> - **Server:** a program that exposes capabilities (tools, and also resources and prompts), executes the requested operations, and holds the data or calls the external API behind them (Google Calendar, Slack).

So an assistant connected to a calendar server and an email server has one host and two clients. With the FastMCP library, a server's tool is a documented Python function with an `@mcp.tool` decorator; the tool's schema is built from its name, signature and docstring.

**Messages** are **JSON-RPC 2.0**: every request has an `id`, a `method` and `params`; every response carries the same `id` and a `result` (or an `error`). The requests a server answers come in families: lifecycle (`initialize`, `ping`), tools (`tools/list`, `tools/call`), resources (`resources/list`, `resources/read`) and prompts (`prompts/list`, `prompts/get`).

> [!example] A calendar server with `list_events(day)` and `add_event(title, day)`
> 1. **Client to server: `tools/list`.** The server answers with each tool's `name`, `description` and `inputSchema`.
> 2. **Host to LLM.** The host turns the list into the chat API's tool schemas and sends them with the messages. The LLM answers with a tool call `add_event(...)`, with a call id.
> 3. **Client to server: `tools/call`** with `{"name": "add_event", "arguments": {"title": ..., "day": ...}}`.
> 4. **Server to client: the result.** The server adds the event and answers with content such as `[{"type": "text", "text": "Event added"}]`.
> 5. **Host to LLM.** The host adds the result, as a tool message linked to the call id, to the messages of the next LLM call, which can then answer the user.
>
> Before step 1, the client opens the connection with an `initialize` handshake (the two sides agree on the protocol version and capabilities). The exchange about the tools themselves starts at `tools/list`.

The LLM never talks to the server: it only sees schemas and results that the host passes on. This is protocol-based tool discovery: the host learns which tools exist by asking the server, instead of having them written into its code. Nothing about the agent loop changes when the tools move to a server; each tool call simply becomes a `tools/call`. More in [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems|Lecture 10]].

## Planning: putting reasoning, memory and tools together

With reasoning ([[Chain-of-Thought Prompting|chain-of-thought]], [[AGAI-L07b - Reasoning in LLMs|Lecture 7]]), memory and tools in place, the agent still has to decide what to use in which order.

> [!definition] Planning
> Deciding what to do, which tools and information are needed, and in what order, to achieve a goal.

> [!example] Book a hotel in Paris for at most 20 euros a night
> A plan: (1) retrieve the user's budget and preferences from memory, (2) search for hotels in Paris, (3) retrieve prices, locations and ratings, (4) compare against the preferences, (5) present the best options, (6) book after the user's authorisation.

A plan is hard to build up front because the agent does not know what its actions will return. It searches, gets 10 hotels, filters for under 20 euros, and observes **0 suitable hotels**. The fixed plan has no step for "nothing fits"; the agent has to reason again ("look outside the city of Paris") and act on that. So planning has to be interleaved with acting and observing.

## ReAct: reasoning and acting in a loop

[[ReAct]] (Yao et al.) turns this interleaving into a method.

> [!definition] ReAct
> A **prompting technique** that enables language models to generate both verbal reasoning (text) and actions (text), iteratively. Agents are instructed to perform an iterative loop: **Thought, Action, Observation**.

- **Thought** makes the model think in multiple steps, as in chain-of-thought.
- **Action** is text that interacts with external tools.
- **Observation** puts the tool's output into the LLM's context.

Being a prompting technique, it needs no training. On a multi-hop question ("*Seven Brief Lessons on Physics* was written by an Italian physicist that has worked in France since what year?"), **reason only** ([[Chain-of-Thought Prompting|chain-of-thought]]) finds the author, Carlo Rovelli, from its own knowledge but makes up the year, with nothing to check it against. **Act only** searches the book but, without thoughts, never works out that it should search Rovelli himself. **ReAct** thinks "find the author, then his career", searches the book, then searches Rovelli, and reads the answer (2000). The thoughts plan the next action; the observations ground the next thought in retrieved facts. The full trace, and reflection on failed attempts ([[Reflexion]]), are in [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems|Lecture 10]].

## What to be able to answer

- Which memory type a stored record is; short-term against long-term memory.
- Context rot; which context management policy a description is, with its advantage and risk; why truncation drops the system prompt first.
- Long-term memory: what to store, when, how to retrieve, pros and cons, stale memories.
- Why an LLM only shows intent; the five steps of tool use; good tool documentation.
- The three ways to define a tool; the native tool-calling loop (who executes, ids, tool messages, when it stops).
- Toolformer: who samples the calls, which calls are kept, how it is trained, findings.
- N × M against N + M; MCP host, client and server; the JSON-RPC messages, in order, from `tools/list` to a `tools/call` result reaching the LLM.
- Planning and why plans break; ReAct against standard, reason-only and act-only.

Full model answers are in the exam questions below.

## Exam questions

> [!exam]- Mock final Q5: which type of memory is the stored flight-booking record?
> At the end of a session, a personal assistant stores: "On 3 March the user asked me to book a flight to Rome; the payment failed because the card had expired." Which type of memory is this record? (a) Working (b) Procedural (c) Episodic (d) Semantic
>
> **Key points:** (c); a dated record of an event, what the agent did and the outcome.
>
> **Answer: (c) Episodic.** It records something the agent experienced: when, what it did, how it turned out. (a) False: working memory is the context of the current call, and this record is stored for later sessions. (b) False: procedural memory is know-how for a task ("check the card's expiry before paying"). (d) False: semantic memory is a fact not tied to an event ("the user lives in Amsterdam").

> [!exam]- Mock final Q6: which context management policy keeps the system prompt and the last N steps?
> An agent sends the LLM its system prompt and the last N steps of its history, and drops all older steps. Which context management policy (or short-term memory policy) is this? (a) Structured Notes (b) Trim / Truncate (c) Store and Retrieval (d) Summarize
>
> **Key points:** (b); older steps are dropped, nothing is compressed, extracted or stored.
>
> **Answer: (b) Trim / Truncate.** Keeping the system prompt plus the last N steps is trimming, which some references call truncation. (a) False: structured notes extract facts into a separate state. (c) False: store and retrieval is long-term memory in an external store. (d) False: summarising asks the LLM to compress the older steps instead of dropping them.

> [!exam]- Mock final Q7: why does an agent with a truncated context stop following its rules?
> An agent's context is truncated: it keeps only the most recent messages that fit in a token budget. Late in a long episode, the agent stops following its rules. Why? (a) Truncation replaces the system prompt with a summary written by the LLM. (b) Truncation drops the oldest messages first, and the system prompt is the oldest message. (c) Truncation keeps only the system prompt and the current observation. (d) Truncation shuffles the messages, so the rules end up in the middle of the context.
>
> **Key points:** (b); the system prompt is the first message, so cutting by age removes it first.
>
> **Answer: (b).** (a) False: truncation writes no summary; that is summarisation. (c) False: then the rules would stay. (d) False: truncation keeps the order and only cuts the oldest part.

> [!exam]- Mock final Q8: which statements about Toolformer (Schick et al., 2023) are correct?
> Which statements about Toolformer (Schick et al., 2023) are correct? (a) The model learns to call tools with reinforcement learning from a task reward. (b) A sampled call is kept if its result makes the following tokens easier to predict. (c) Human annotators label which API calls are useful. (d) Candidate API calls are sampled by the language model itself, prompted with a few examples of tool use.
>
> **Key points:** (b) and (d); self-supervised filtering by the loss on the following tokens, then fine-tuning.
>
> **Answer: (b), (d).** (a) False: there is no RL and no task reward; the model is fine-tuned with the language-modelling objective on the filtered text. (b) True: the filter keeps calls whose result lowers the loss on the following tokens. (c) False: no human labels calls; people only write a few example calls per tool. (d) True: the model itself, prompted with a few examples, proposes the candidates.

> [!exam]- Mock final Q9: which statements about the loop of native tool calling are correct?
> Which statements about the loop of native tool calling are correct? (a) For functions defined by the application, the model provider executes the function. (b) The model can return several tool calls in one response, each with its own id. (c) The result of a tool is sent back as a new system prompt. (d) The tool schemas are sent with every request to the model. (e) The loop ends when the model answers without a tool call, or when a step limit is reached.
>
> **Key points:** (b), (d) and (e); the application executes, results return as tool messages with the call id.
>
> **Answer: (b), (d), (e).** (a) False: the model only returns the call; the application executes its own functions. (b) True: `tool_calls` is a list, each call with an id. (c) False: the result goes back as a tool message linked to the call's id. (d) True: the model keeps nothing between requests, so the tool definitions go with each one. (e) True: an answer without a tool call is the final answer; a step limit stops endless loops.

> [!exam]- Mock final Q10: which three components make up MCP's architecture?
> Which three components make up the architecture of the Model Context Protocol (MCP)? (a) Agent Card, task and artifact (b) Planner, executor and verifier (c) Host, client and server (d) Actor, evaluator and self-reflection
>
> **Key points:** (c); host (the application), one client per server, servers that expose tools.
>
> **Answer: (c).** (a) False: Agent Card, task and artifact are A2A concepts, for talking to other agents. (b) False: that is a planning pattern, no part of MCP. (d) False: those are Reflexion's three modules.

> [!exam]- Mock final Q11: a calendar MCP server; roles and the message sequence (8 points)
> You give a personal assistant access to a calendar through an MCP server written with FastMCP, with two tools: list_events(day) and add_event(title, day). (a) Explain the roles of the host, the client and the server in this setup. (4 points) (b) List, in order, the (JSON-RPC) messages exchanged from the start of the session until an event has been added with add_event. State who sends each message, and how the result reaches the LLM. (4 points)
>
> **Key points:** host: the application that runs the loop and calls the LLM; client: one connection per server inside the host; server: exposes and executes the tools, holds the calendar; tools/list from the client, schemas to the LLM, tools/call from the client, result back, added as a tool message linked to the call id.
>
> **(a)** Host: the agent application (the harness), which runs the loop, calls the LLM and decides what to execute. Client: inside the host, a connection to one server. The host creates one client per server, so two clients if it also uses an email server. Server: exposes the tools (and resources and prompts), executes them and holds the calendar.
>
> **(b)** (1) Client to server: `tools/list`, to receive, from the server, the list of tools and formats available. The server answers with the `name`, `description` and `inputSchema` of each tool. (2) The host sends the messages and the schemas to the LLM, which answers with the call `add_event(...)`. (3) Client to server: `tools/call` with `{"name": "add_event", "arguments": {...}}`. (4) The server adds the event and answers with content such as `[{"type": "text", "text": "Event added"}]`. (5) The host adds the result, linked to the call id, to the messages of the next LLM call.
>
> Optionally, before (1): the client opens the session with `initialize`, agreeing on the protocol version and capabilities.

> [!exam]- A personal assistant with memory: types, a policy that loses its rules, long-term records (8 points)
> A travel assistant handles long chat sessions and is used by the same user every week. (a) Give one record it could store for each of episodic, semantic and procedural memory. (3 points) (b) After about 40 turns it stops answering in the required format. Its context holds the newest messages that fit in a token budget. Explain why, and propose a policy that fixes it, with one trade-off. (3 points) (c) Describe what it should write to long-term memory, when, and how it retrieves it; name one risk. (2 points)
>
> **Key points:** episodic: a dated event and outcome; semantic: a fact about the user; procedural: know-how for a task; truncation drops the oldest message, the system prompt with the format; trim keeps it but loses old facts, or summarise or notes; write at the end of a session, consolidate, retrieve the most similar records of this user into the system prompt; outdated memories.
>
> **(a)** Episodic: "On 3 March the user booked a hotel in Rome; the first card was declined." Semantic: "The user prefers window seats." Procedural: "Before booking, confirm the dates with the user."
>
> **(b)** This is truncation. It drops the oldest messages first, and the system prompt, which holds the format and the rules, is the oldest message, so once the conversation exceeds the budget the instructions are gone. Trimming fixes it: always keep the system prompt plus the last N turns. Trade-off: relevant older facts (a preference stated in turn 3) are still dropped, so it can be combined with a summary (compact, but details can be lost or distorted) or structured notes (targeted, but someone must decide what to store).
>
> **(c)** At the end of a session, write facts (preferences, documents) and short episode records to an external store, merging records about the same thing into one that is updated. At the start of the next session, retrieve the records of this user most similar to the request into the system prompt. Risk: retrieved memories can be outdated (the user moved) or used in the wrong context, or retrieval can miss the relevant record; dating facts and letting new observations override them limits this.

> [!exam]- Multiple selection (select all that apply). Which statements about MCP are correct?
> (a) A client is a connection to one server, so a host using three servers has three clients. (b) The LLM sends `tools/call` to the server itself. (c) MCP messages are JSON-RPC 2.0: a request has a method and params, a response a result or an error. (d) A server can expose resources and prompts as well as tools. (e) MCP lets an agent find and talk to other agents through their Agent Cards.
>
> **Key points:** (a), (c) and (d); the host's client sends the requests; agent-to-agent is A2A.
>
> **Answer: (a), (c), (d).** (b) False: the LLM only writes the tool call; the client in the host sends `tools/call`. (e) False: Agent Cards belong to A2A; MCP connects an agent to its tools.

## Flashcards

> [!card]- What is memory, for an agent?
> Information that can be retained or retrieved to guide decisions.

> [!card]- Why must an LLM agent's memory be engineered by the code around it?
> Each call sees only the messages sent with it.

> [!card]- What is working memory, as implemented in an LLM agent?
> The chat history continuously fed back to the LLM.

> [!card]- Which memory type is a stored record of an event: what the agent did and the outcome?
> Episodic memory.

> [!card]- Which memory type is a fact not tied to any event, such as "the user lives in Amsterdam"?
> Semantic memory.

> [!card]- Which memory type is know-how for a task, such as stored debugging lessons?
> Procedural memory.

> [!card]- How do episodic and semantic memory differ?
> Episodic records events and their outcomes; semantic holds facts not tied to an event.

> [!card]- What is short-term memory in an LLM agent?
> What is kept from the current episode or session: the conversation or a compressed version.

> [!card]- What is long-term memory in an LLM agent?
> What is kept across sessions in an external store and retrieved when relevant.

> [!card]- What is context rot?
> As tokens in the context window increase, the model's ability to recall information from it decreases.

> [!card]- What is a context management policy?
> A rule for what stays in the prompt as the history grows.

> [!card]- What does truncation do to the history?
> Drops older messages beyond a fixed context or token limit.

> [!card]- Why does an agent with a truncated context stop following its rules late in an episode?
> Truncation cuts the oldest messages first, and the system prompt with the rules is oldest.

> [!card]- Which policy keeps the system prompt plus the last N steps?
> Trimming (in some references, and some exam options, "Trim / Truncate").

> [!card]- What does trimming require that truncation does not?
> Deciding what is relevant enough to keep.

> [!card]- What does summarisation do to the history?
> The LLM compresses older history into a shorter summary.

> [!card]- Why is summarisation a risky short-term memory policy?
> Information can be distorted or omitted, and the LLM can add errors.

> [!card]- What does note-taking (structured notes) keep?
> Important facts, decisions, goals and progress, in a structured state.

> [!card]- Why does note-taking need human effort even when code writes the notes?
> Someone must decide what to store and when to update it.

> [!card]- What is the store and retrieval policy?
> Save information to an external store; retrieve the relevant part into the prompt later.

> [!card]- Give two advantages of long-term memory in an external store.
> Continuity across sessions; it holds more than fits in the context.

> [!card]- Why can long-term memory hurt an agent?
> Retrieved memories can be outdated or used in the wrong context; retrieval can fail.

> [!card]- In Lab 3, when does the agent write and retrieve long-term memory?
> It writes at the end of each day and retrieves at the start of the next.

> [!card]- What is consolidation in long-term memory?
> Merging facts about one thing into one record that is updated.

> [!card]- How can an agent limit the damage of outdated memories?
> Date each fact and prefer recent ones, or let new observations override memories.

> [!card]- What is context engineering?
> Curating what goes into the limited context window from all possible information.

> [!card]- How does context engineering differ from prompt engineering?
> Prompt engineering writes one prompt for one query; context engineering curates the context at every turn.

> [!card]- What is compaction in Claude Code?
> Summarising a long conversation so the agent continues from the summary.

> [!card]- Why does tool use need human support?
> An LLM only produces text, so it can only show the intent to use a tool.

> [!card]- Name the five steps of making tools usable by an agent.
> Tool creation, tool definition, tool selection and learning, tool calling, tool output processing.

> [!card]- Why is documentation essential when creating a tool for an LLM?
> The model never sees the code; name and description are its whole interface.

> [!card]- What is native function calling?
> Passing tools as JSON schemas in a separate API argument; the model returns structured tool-call objects.

> [!card]- What is protocol-based tool discovery?
> Tools offered through standardised interfaces, discovered at run time, as in MCP.

> [!card]- What are the two ways an LLM can come to select the right tool?
> Infer it from the tool's name and description, or be trained for tool calling.

> [!card]- In native tool calling, who executes the function the model names?
> The application; the model provider only returns the call.

> [!card]- How many tool calls can one model response contain?
> Several, each with its own id.

> [!card]- How does a tool result go back to the model?
> As a tool message linked to the call's id.

> [!card]- Why are the tool schemas sent with every request?
> The model keeps nothing between requests.

> [!card]- When does the native tool-calling loop end?
> When the model answers without a tool call, or a step limit is reached.

> [!card]- Who proposes Toolformer's candidate API calls?
> The language model itself, prompted with a few example calls.

> [!card]- Which sampled calls does Toolformer keep?
> Those whose result lowers the model's loss on the following tokens.

> [!card]- How is Toolformer trained on the kept calls?
> Fine-tuning with the ordinary language-modelling objective; no reinforcement learning.

> [!card]- Why is Toolformer's training data self-supervised?
> No human labels useful calls; the text's own predictability decides.

> [!card]- Why does Toolformer's filter also compare against the call without its result?
> To check that the result, not merely the call's text, helps prediction.

> [!card]- Name Toolformer's four steps.
> Sample API calls, execute them, filter them, build a dataset and fine-tune.

> [!card]- How does a fine-tuned Toolformer use a tool while generating?
> It writes a call; decoding pauses, the tool runs, the result is inserted.

> [!card]- Why can Toolformer not chain tools?
> Each tool's calls were sampled independently, so no chained examples exist.

> [!card]- What did Toolformer find about model size?
> Small models did about as well without tools; the benefit appeared only from a certain size.

> [!card]- How does MCP turn N × M integrations into N + M?
> Each application implements MCP once and each tool provider writes one server.

> [!card]- Name the three components of MCP's architecture.
> Host, client and server.

> [!card]- What is an MCP client?
> A connection inside the host to exactly one server.

> [!card]- How many MCP clients does a host with a calendar server and an email server have?
> Two: one client per server.

> [!card]- What does an MCP server do?
> Exposes tools, resources and prompts, and executes the requested operations.

> [!card]- Which MCP message opens a session?
> initialize: agree on protocol version and capabilities.

> [!card]- Which MCP message discovers a server's tools, and what comes back?
> tools/list; each tool's name, description and inputSchema.

> [!card]- Which MCP message runs a tool, and who sends it?
> tools/call, sent by the client in the host.

> [!card]- How does an MCP tool result reach the LLM?
> The host adds it, linked to the call id, to the next LLM call.

> [!card]- Why does the LLM never talk to an MCP server directly?
> It only writes tool calls; the host's client sends the requests.

> [!card]- Why is it hard to build an agent's plan up front?
> Observations are unknown in advance; one like "0 hotels found" forces a new plan.

> [!card]- What is ReAct?
> A prompting technique making an LLM generate reasoning and actions as text, iteratively.

> [!card]- Name the three steps of the ReAct loop.
> Thought, Action, Observation.

> [!card]- True or false: truncation that keeps the most recent messages always keeps the system prompt.
> **False.** The system prompt is the oldest message, so it goes first.

> [!card]- True or false: trimming drops older messages purely because they exceed a fixed token limit.
> **False.** That is truncation; trimming removes what is judged less useful.

> [!card]- True or false: a policy that keeps more tokens always performs better.
> **False.** Context rot lowers recall as the context grows.

> [!card]- True or false: long-term memory in an external store can be updated without retraining the LLM.
> **True.** The store is separate from the model's weights.

> [!card]- True or false: Toolformer keeps a sampled call if its result makes the preceding tokens easier to predict.
> **False.** It is the following tokens.

> [!card]- Multiple selection: which are disadvantages of summarisation as short-term memory? (A) Loses details (B) Can introduce errors (C) Cannot handle long histories (D) Removes the system prompt
> **A and B.** Summaries handle long histories; dropping the system prompt is truncation's risk.

> [!card]- Multiple selection: which statements about Toolformer are correct? (A) The LM samples candidate calls itself (B) It is trained with RL from a task reward (C) A call is kept if its result lowers the loss on the following tokens (D) Humans label useful calls
> **A and C.** No RL and no human labels: self-supervised filtering, then fine-tuning.

> [!card]- Multiple selection: which statements about native tool calling are correct? (A) One response can hold several calls with their own ids (B) The provider executes the functions (C) Schemas are sent with every request (D) Results return as a system prompt
> **A and C.** The application executes; results return as tool messages.

## Links

- **Course:** [[AGAI - Overview|Course overview]]
- **Lab:** [[AGAI-Lab03 - Reasoning, Memory and Tools]] (Coin House: memory strategies, tool schemas, MCP)
- **Lectures:** [[AGAI-L01 - Agents, Multiagent Systems and Agentic AI]] (LLM agents: role, memory, tools, planning; first look at ReAct), [[AGAI-L06b - What Would Make a Chatbot an Agent]] (AI agent as LLM plus harness), [[AGAI-L07b - Reasoning in LLMs]] (reasoning, chain-of-thought), [[AGAI-L09 - Agentic Retrieval]] (RAG and search agents), [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems]] (ReAct in depth, Reflexion, MCP)
- **Concepts:** [[Agent Memory]], [[Tool Calling]], [[Toolformer]], [[Model Context Protocol (MCP)]], [[ReAct]], [[Chain-of-Thought Prompting]], [[LLM Agent]], [[Agent Harness]], [[Retrieval-Augmented Generation]], [[Reflexion]], [[Large Language Models (LLM)]]
- **Source:** Agentic Artificial Intelligence, Lecture 8 (UvA), "Tools, Memory, ReAct", 19 November 2026. Lab 3 notebook (Coin House: memory strategies, tool schemas, MCP).
- **Works cited:** T. Schick et al., "Toolformer: Language models can teach themselves to use tools", NeurIPS 2023. S. Yao et al., "ReAct: Synergizing reasoning and acting in language models", ICLR 2023, https://react-lm.github.io. Anthropic, "Effective context engineering for AI agents", https://www.anthropic.com/research/effective-context-engineering-for-ai-agents. OpenAI, function calling guide, https://developers.openai.com/api/docs/guides/function-calling. Model Context Protocol, https://modelcontextprotocol.io/. FastMCP, https://gofastmcp.com.
