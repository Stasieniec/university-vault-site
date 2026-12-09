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
> An LLM forgets everything between calls and cannot act on the world. The harness (the code around the model) adds memory, tools and planning. **Memory** is what we put back into the prompt: short-term memory is the current conversation, kept in check by truncating, trimming, summarising or note-taking; long-term memory is an external store read across sessions. Choosing what enters the context window is **context engineering**.
>
> **Tools** are functions the agent can call, but the model only writes the *intent* to call one: people must create and define the tool, help the model select it (Toolformer trains a model to), execute the call and feed the result back. **MCP** standardises how applications connect to tools. **Planning** decides what to do in what order; because plans break on unexpected observations, **ReAct** loops Thought, Action, Observation.
>
> It feeds the final exam (format expected to be like the midterm's). Likely targets: the component lists, each memory strategy's advantage and risk, MCP's roles, and ReAct against reason-only and act-only.

## What memory means for an LLM agent

An LLM has no memory of its own. Each call sees only the messages sent with it, so anything the agent should "remember" has to be put back into the prompt by the code around the model. Memory is something we engineer.

> [!definition] Memory
> Information that can be retained or retrieved to guide decisions.

Four kinds of memory, borrowed from human cognition, each have an agent version:

- **Working memory**: information held while it is being used. In an agent: the chat history continuously fed back to the LLM.
- **Episodic memory**: memory of personally experienced events. In an agent: a record of the actions it took and their outcomes.
- **Semantic memory**: general knowledge and facts, not tied to experience. In an agent: querying an external database, or the knowledge stored in the model's weights.
- **Procedural memory**: how to perform skills. In an agent: knowledge in the weights, or stored experiences such as Claude Code's Auto Memory (Markdown memory files kept across sessions) or lessons learned while debugging.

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

**Truncation** cuts the content beyond a fixed (token) limit, keeping the most recent part. It is simple, fast, predictable and bounded. But it loses information indiscriminately and can remove critical instructions: the oldest messages fall out first, and the system prompt is the oldest of all.

**Trimming** selectively removes messages or content judged less useful, for example by keeping only N messages. Lab 3's version keeps the system prompt plus the last N steps, so the instructions always stay and older steps go. It preserves more of what matters than truncation, but someone has to decide what counts as relevant, and a fixed rule still loses relevant older information: a door the agent saw ten steps ago is forgotten. (Some sources use the two words interchangeably; in this course trimming is the relevance-based cut.)

**Summarisation** asks the LLM to summarise the history; the prompt carries the summary plus the latest steps. It keeps task continuity compactly and handles long histories. But a summary loses details, and the LLM can introduce errors into it.

**Note-taking** extracts the important information into **notes**: structured facts, decisions, progress and constraints. It preserves exactly what matters and supports retrieval. Notes can be written by code (in the Coin House: doors found per room, rooms visited, where coins were seen) or by the agent itself. Either way it needs maintenance and human effort, because someone has to decide which facts are relevant.

| Strategy | Main advantage | Main risk |
|---|---|---|
| Truncation | simple, bounded | can drop the instructions |
| Trimming | keeps what is judged relevant | must decide what is relevant |
| Summarisation | compact, long histories | lost details, errors |
| Note-taking | keeps key facts, retrievable | needs maintenance |

## Long-term memory: a store outside the model

> [!example] Long-term memory in the Coin House
> The agent works in the same house every day. The doors do not change, and red coins almost always appear in the kitchen or the study. Each evening it writes records to an external store: the door map, the rooms where coins were seen, and a short lesson written by the LLM ("look in the kitchen first"). Next morning it retrieves the most similar records into its system prompt and walks straight to the right rooms.

The door map and coin rooms are semantic memory. The lesson sits in two places: the four-type list puts stored lessons under procedural memory, while Lab 3 (and Reflexion, [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems|Lecture 10]]) calls such reflections episodic.

**Advantages:**
- Continuity across sessions.
- It can store more than fits in the current context.
- If stored externally, it can be updated without retraining the LLM.

**Disadvantages:**
- Retrieved memories may be outdated, or used in the wrong context. In Lab 3 the house is renovated on day 4 (new doors, red coins now in the pantry and laundry), but the agent remembers the old house. And if the store also holds records about another house, retrieval that does not filter by house returns them too.
- Searching for and selecting the relevant memories can fail.

Retrieving from an external store to inform generation is the idea behind [[Retrieval-Augmented Generation|retrieval-augmented generation (RAG)]], the topic of [[AGAI-L09 - Agentic Retrieval|Lecture 9]].

## Context engineering

All of this is one problem: what goes into the prompt at each step. For a single question, writing a good prompt is **prompt engineering**. An agent runs many turns, and at each one a growing pool could go in: documents, tool definitions, memory files, instructions, the history, tool results. Each turn's tool results join the pool for the next turn, so something has to choose.

> [!definition] Context engineering (Anthropic)
> The art and science of curating what will go into the limited context window from that constantly evolving universe of possible information.

The aim, in Anthropic's words: "find the smallest set of high-signal tokens that maximize the likelihood of your desired outcome."

Claude Code, Anthropic's coding agent, uses three techniques that match the strategies above:

- **Compaction**: a long conversation is summarised and the agent continues from the summary (summarisation).
- **Structured note-taking**: the agent writes notes to an external store and reads them back when needed (note-taking).
- **Persistent .md files (Auto Memory)**: Markdown files that survive across sessions (long-term memory).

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
> ```python
> def route_to(room: str) -> str:
>     """Compute the shortest route from your current
>     room to another room, using only existing doors.
>     Does not move you and does not use a step: call
>     move() for each step of the route.
>
>     Args:
>         room: the name of the target room, e.g.
>             'pantry' or 'living room'
>
>     Returns:
>         The moves to make, e.g. 'go east; go south',
>         or an explanation if the room is unknown.
>     """
>     if room not in ROOMS:
>         return (f"Unknown room '{room}'. "
>                 f"Rooms: {', '.join(ROOMS)}.")
>     ...
> ```
> The bad version does exactly the same thing:
> ```python
> def rt(r: str) -> str:
>     return route_to(r)
> ```

The good version has a descriptive name, and its docstring says what the tool does, what it does *not* do (it does not move you or use a step), valid argument values, and what comes back, including the failure case. For an unknown room it returns a message listing the valid rooms, so the model can correct itself on the next call. From `rt(r)` the model has to guess all of this.

### Tool definition: telling the model a tool exists

There are three ways to make the model aware of a tool.

**Describe it in the (system) prompt.** The old way:

```text
You have access to the following tools:
1. search_web(query: string)
   Searches the internet for information
```

The model writes its call as free text (for example a JSON object), which our code must find and parse. Every part can go wrong: no JSON, a tool that does not exist, a missing argument.

**Native function (tool) calling.** Define each tool as a **JSON schema** (its name, description, and parameters with their types and descriptions) and pass it to the LLM API as a separate argument (`tools=...`). The model answers with a structured tool-call object instead of free text. Lab 3 used this. Two separate examples show the two sides. A tool definition, for a horoscope tool:

```python
tools = [{
  "type": "function",
  "name": "get_horoscope",
  "description": "Get today's horoscope (...)",
  "parameters": {
    "type": "object",
    "properties": {
      "sign": {
        "type": "string",
        "description": "An astrological sign (...)"
      }
    },
    ...
  }
}]
```

And the model's output, for a different (weather) tool:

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

1. **Sample API calls.** Show the model a few examples of how to use the tools, then let it generate candidate tool calls at appropriate positions in existing text.
2. **Execute API calls.** Run the candidates with the actual tools and collect their results.
3. **Filter API calls.** Compare the model's loss on predicting the text that follows, with and without the tool result. Keep only the calls that improved its prediction.
4. **Construct a dataset and fine-tune.** Insert the kept calls and results into the training text, and fine-tune the model on it.

The key is step 3: no human labels which calls are useful. A call is useful if its result makes the following words easier to predict. A calculator call before "...so the total is 1,450 euros" helps; a Wikipedia search before "Hello" does not. That makes the data **self-supervised**: the text supervises itself.

### Tool calling and output processing

Once the model has emitted a tool call, code must execute it. In Lab 3 the core is one line:

```python
str(tools[tool_name](**arguments))
```

`tools` is a dictionary from tool names to functions, so `tools[tool_name]` looks up the function the model named; `**arguments` passes the parsed arguments as keyword arguments; `str(...)` turns the result into text the model can read. Around this line the lab's code checks that the tool exists and that no argument is missing or unknown, and returns any error to the model as the tool result instead of crashing.

The **tool calling flow** (from OpenAI's function-calling guide) has two parties: the **application** (our code) and the **model**. The model decides which tool to call and with which arguments; the application executes it and sends the result back. With a weather example:

1. The application sends the model the tools it could call, `get_weather(location)`, and the question "What is the weather in Paris?".
2. The model replies with a tool call: `get_weather("paris")`.
3. The application executes the function: the result is a temperature of 14.
4. The application sends a second request: all prior messages plus the tool output.
5. The model gives a final response ("It is currently 14°C in Paris"), or more tool calls, and the loop repeats.

Step 4 resends *all prior messages* because the model has no memory between the two requests: this is short-term memory at work.

## MCP: one standard connection between applications and tools

With $N$ LLM applications and $M$ tools, if every application writes its own integration for every tool, that is $N \times M$ integrations, each with its own authentication and request format (Google Calendar, Slack, Teams, GitHub...).

The [[Model Context Protocol (MCP)|Model Context Protocol (MCP)]] is an open standard for how an LLM connects to tools, called the "USB-C port of AI" (one connector that fits every device). Each tool provider writes one **MCP server**, each application implements MCP once, and any application can use any server: $N + M$ instead of $N \times M$.

The roles:

- **MCP host**: the AI application the user talks to. It contains the **AI model** (decides which tool to use) and an **MCP client** (talks MCP to the servers).
- **MCP server**: a program that exposes tools (such as `send_slack_message` or `get_calendar_events`) and calls the external API behind them. (With the FastMCP library, a server's tool is a documented Python function with an `@mcp.tool` decorator.)

One request:

1. The user sends a request to the host.
2. The client asks the server which tools exist (`tools/list`); the server returns their descriptions.
3. The model, inside the host, decides which tool to use.
4. The client asks the server to run that tool (`tools/call`).
5. The server executes the request against the external API and gets the result.
6. The server returns the result to the host, which answers the user.

This is protocol-based tool discovery: the host learns which tools exist by asking the server, instead of having them written into its code. More in [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems|Lecture 10]].

## Planning: putting reasoning, memory and tools together

With reasoning ([[Chain-of-Thought Prompting|chain-of-thought]], [[AGAI-L07b - Reasoning in LLMs|Lecture 7]]), memory and tools in place, the agent still has to decide what to use in which order.

> [!definition] Planning
> Deciding what to do, which tools and information are needed, and in what order, to achieve a goal.

> [!example] Book a hotel in Paris for at most 20 euros a night
> A plan: (1) retrieve the user's budget and preferences from memory, (2) search for hotels in Paris, (3) retrieve prices, locations and ratings, (4) compare against the preferences, (5) present the best options, (6) book after the user's authorisation.

A plan is hard to build up front because the agent does not know what its actions will return:

| Stage | Agent's activity |
|---|---|
| Reasoning | I need to find hotels in Paris. |
| Action | Call the hotel search API. |
| Observation | 10 hotels and their prices. |
| Reasoning | Filter hotels under 20 euros. |
| Action | Call a filtering tool. |
| Observation | **0 suitable hotels.** |
| Reasoning | **Look outside the city of Paris.** |
| Action | Retrieve hotels in nearby cities. |
| Observation | The best options. |
| Final answer | Present suitable hotels. |

The fixed plan had no step for "nothing fits". So planning has to be interleaved with acting and observing.

## ReAct: reasoning and acting in a loop

[[ReAct]] (Yao et al.) turns this interleaving into a method.

> [!definition] ReAct
> A **prompting technique** that enables language models to generate both verbal reasoning (text) and actions (text), iteratively. Agents are instructed to perform an iterative loop: **Thought, Action, Observation**.

- **Thought** makes the model think in multiple steps, as in chain-of-thought.
- **Action** is text that interacts with external tools.
- **Observation** puts the tool's output into the LLM's context.

Being a prompting technique, it needs no training. The hotel table above is a ReAct loop.

### Why both halves are needed

A multi-hop question (one that needs facts from several Wikipedia pages): *"Seven Brief Lessons on Physics was written by an Italian physicist that has worked in France since what year?"* The answer is 2000.

**Standard prompting** (just answer): "1986". A guess.

**Reason only** ([[Chain-of-Thought Prompting|chain-of-thought]]): "Seven Brief Lessons on Physics was written by Carlo Rovelli. Carlo Rovelli has worked in France since 1990." Wrong. Its own knowledge finds the author, but the year comes from its parameters with nothing to check it against, so it is made up.

**Act only** (tool calls, no thoughts): Search[Seven Brief Lessons on Physics] returns the book's page, which names Carlo Rovelli. Lookup[Carlo Rovelli] returns the same sentence. Finish[1983]. Wrong. The actions reach real information, but without thoughts the agent never works out that it should search for Rovelli himself.

**ReAct**:
> **Thought 1:** Search the book, find its author, then find since when the author has worked in France.
> **Act 1:** Search[Seven Brief Lessons on Physics]
> **Obs 1:** ...by the Italian physicist Carlo Rovelli...
> **Thought 2:** The author is Carlo Rovelli. Search him next.
> **Act 2:** Search[Carlo Rovelli]
> **Obs 2:** ...has worked in Italy, the United States and, since 2000, in France...
> **Thought 3:** So the answer is 2000.
> **Act 3:** Finish[2000]

Correct. The thoughts decompose the question and pick the next action; the observations ground the next thought in retrieved facts. Reasoning alone hallucinates, acting alone has no plan. ReAct in depth, and reflection on failed attempts ([[Reflexion]]), come in [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems|Lecture 10]].

## What to be able to answer

- The four memory types; short-term against long-term memory.
- Context window and context rot; the four short-term strategies with an advantage and a risk each.
- Long-term memory's pros and cons; context engineering; Claude Code's three techniques.
- Why an LLM only shows intent; the five steps of tool use; good tool documentation.
- The three ways to define a tool; the tool calling flow.
- Toolformer's four steps and why its data is self-supervised.
- N × M against N + M; MCP host, client and server; the MCP flow.
- Planning and why plans break; ReAct against standard, reason-only and act-only.

Full model answers are in the exam questions below.

## Exam questions

> [!exam]- (a) Distinguish short-term from long-term memory in an LLM agent. (b) Give two reasons why keeping the full conversation history in the prompt is a problem. (c) Describe truncation, trimming, summarisation and note-taking, with one advantage and one disadvantage of each. (10 points)
> **Key points:** short-term: the current session's conversation, possibly compressed; long-term: kept across sessions in an external store, retrieved when relevant; the history can exceed the context window, and context rot means more tokens give worse recall; truncation cuts at a token limit (bounded, can drop instructions); trimming removes what is judged less useful (keeps the instructions, needs a relevance rule); summarisation and note-taking compress (compact, but lose details or add errors, or need maintenance).
>
> (a) Short-term memory is what the agent keeps from the current episode or session: the conversation so far, or a compressed version of it, sent back to the model with every call. Long-term memory is what the agent keeps across episodes or sessions, in an external store such as a database, and retrieves when it is relevant.
>
> (b) The history grows with every step and can exceed the context window. Even when it fits, context rot means that as the number of tokens in the context grows, the model's ability to accurately recall information from it decreases. So more context can make the agent worse.
>
> (c) **Truncation** cuts everything beyond a token limit. It is simple, fast, predictable and bounded, but loses information indiscriminately and can remove critical instructions such as the system prompt. **Trimming** selectively removes content judged less useful, for example keeping the system prompt plus the last N steps as in Lab 3. It preserves the instructions, but someone has to decide what is relevant, and relevant older facts can still go. **Summarisation** asks the LLM to summarise the history. It keeps task continuity compactly and handles long histories, but loses details and can introduce errors. **Note-taking** extracts important information into structured notes (facts, decisions, progress, constraints). It preserves what matters and supports retrieval, but needs maintenance and human effort to decide what is relevant.

> [!exam]- (a) Explain the four kinds of memory borrowed from human cognition and how each is implemented in an AI agent. (b) Give two advantages and two disadvantages of long-term memory, illustrated with an example. (10 points)
> **Key points:** working: chat history fed back; episodic: record of actions and outcomes; semantic: external database or weights; procedural: weights or stored lessons; long-term memory gives continuity, holds more than fits, updates without retraining; but memories can be outdated or misplaced and retrieval can fail; Coin House renovation as outdated memory.
>
> (a) **Working memory** is information held while it is used; in an agent it is the chat history continuously fed back to the LLM. **Episodic memory** is memory of experienced events; an agent keeps a record of the actions it took and their outcomes. **Semantic memory** is general knowledge and facts not tied to experience; an agent queries an external database, or relies on knowledge in its weights. **Procedural memory** is knowing how to perform skills; it lives in the weights, or in stored experiences such as Claude Code's Auto Memory or lessons learned while debugging.
>
> (b) Long-term memory supports continuity across sessions, can store more than fits in the context, and if stored externally can be updated without retraining the model. But retrieved memories may be outdated or used in the wrong context, and searching for the relevant memories can fail. In Lab 3's Coin House, the agent stores the door map and the rooms where coins appeared at the end of each day and retrieves them next morning, so it goes straight to the kitchen and study. When the house is renovated on day 4 (new doors, red coins now in the pantry and laundry), the remembered map and coin rooms are outdated and send the agent the wrong way.

> [!exam]- (a) Why does tool use need human support, if the LLM decides which tool to call? (b) Name and explain the five steps of making a tool usable by an agent. (c) Describe the three ways to make an LLM aware of a tool. (10 points)
> **Key points:** an LLM only produces text, so it can only show the intent to use a tool; creation (with documentation, since the model sees only name and descriptions), definition, selection and learning, calling, output processing; prompt description parsed from free text; native calling with JSON schemas and structured tool-call objects; protocol-based discovery (MCP).
>
> (a) The model only generates text. It can express the intent to use a tool by writing a tool call, but cannot execute anything. Code written by people must make the tool available, run it and return the result.
>
> (b) **Tool creation:** implementing the function and documenting it; the LLM never sees the code, so a descriptive name, what the tool does and does not do, valid argument values, the return value and informative errors are its whole interface. **Tool definition:** making the agent aware of which tools exist. **Tool selection and learning:** the agent reasoning about which tool to use, by inferring from names and descriptions or through training (Toolformer). **Tool calling:** parsing the model's tool call and executing the function with its arguments. **Tool output processing:** feeding the result back to the LLM as a message so it can continue.
>
> (c) The old way describes the tools in the (system) prompt, and the model writes its call as free text that our code must find and parse, which can fail in many ways. With native function calling, each tool is defined as a JSON schema (name, description, typed parameters) passed to the API as a separate `tools=...` argument, and the model returns a structured tool-call object with an id, the function name and the arguments as a JSON string. With protocol-based discovery, tools are offered through a standard interface such as MCP, and the application asks a server at run time which tools it has.

> [!exam]- (a) What problem does the Model Context Protocol solve? (b) Describe the roles of MCP host, client and server, and the flow of one request. (10 points)
> **Key points:** N applications and M tools need N × M integrations, each with its own authentication and requests; MCP is one standard (the USB-C port of AI), bringing it to N + M; host: the AI application, holding the model (decides which tool) and the client (speaks MCP); server: exposes tools in front of an external API; flow: request, tools/list, descriptions, model picks, tools/call, API call, result back, response.
>
> (a) With N LLM applications and M tools, connecting every application to every tool separately needs N × M integrations, each requiring knowledge of that tool's authentication and request format. MCP standardises how an LLM connects to tools, like a USB-C port: tool providers write one MCP server, applications implement MCP once, and any application can use any server, which brings the count down to N + M.
>
> (b) The MCP host is the AI application. It contains the AI model, which decides which tool to use, and an MCP client, which communicates over the protocol. An MCP server is a program that exposes tools (for example `send_slack_message`) and calls the external API behind them. The user sends a request to the host; the client asks the server which tools exist (tools/list) and receives their descriptions; the model picks a tool; the client calls it (tools/call); the server executes the request against the external API; the result goes back to the host, which answers the user.

> [!exam]- (a) Define planning for an LLM agent, and explain with the Paris hotel example why a plan is hard to build up front. (b) Describe ReAct. (c) Compare standard prompting, reason-only, act-only and ReAct on a multi-hop question. (10 points)
> **Key points:** planning: what to do, which tools and information, in what order, to reach a goal; observations are unknown in advance, and 0 hotels under 20 euros forces a new plan; ReAct: a prompting technique looping Thought (multi-step reasoning), Action (tool call as text), Observation (tool output in context); standard guesses, reason-only hallucinates the year, act-only never plans the second hop, ReAct searches both and answers 2000.
>
> (a) Planning is deciding what to do, which tools and information are needed, and in what order, to achieve a goal. For "book a hotel in Paris for at most 20 euros a night", a plan might be: retrieve the budget and preferences from memory, search hotels, get prices and ratings, compare, present, and book after authorisation. But the agent cannot know what its actions will return. When the filter finds 0 hotels under 20 euros, the fixed plan has no next step; the agent has to reason again ("look outside the city of Paris") and act on that. So planning has to be interleaved with acting and observing.
>
> (b) ReAct is a prompting technique that makes a language model generate both verbal reasoning and actions, as text, in an iterative loop of Thought, Action, Observation. The thought makes the model reason in multiple steps, as in chain-of-thought; the action is text that calls an external tool; the observation is the tool's output, added to the context for the next thought. It needs no training.
>
> (c) On "Seven Brief Lessons on Physics was written by an Italian physicist that has worked in France since what year?", standard prompting answers 1986, a guess. Reason-only (chain-of-thought) correctly names Carlo Rovelli from its own knowledge, but then says he has worked in France since 1990, a hallucinated fact with nothing to check it against. Act-only searches the book and looks up Rovelli but gets the same sentence back, never plans to search Rovelli himself, and finishes with 1983. ReAct thinks that it must find the author and then the author's career, searches the book, then searches Carlo Rovelli, reads "since 2000, in France" and answers 2000. Reasoning gives the plan, acting gives grounded facts.

> [!exam]- Multiple choice: in Toolformer, which tool calls are kept for fine-tuning? (A) Calls a human annotator marked as correct (B) Calls whose result lowers the model's loss on the following text (C) Calls that executed without an error (D) All calls the model sampled
> **Key points:** B; filtering compares loss with and without the tool result.
>
> **B.** Toolformer is self-supervised: there is no annotator, and a call that runs fine but does not help predict the following text is dropped.

> [!exam]- Multiple selection: which statements about native tool calling are true? (A) Tools are passed to the API as JSON schemas in a separate argument (B) The model executes the tool itself (C) The model returns a structured tool-call object (D) The application must send the tool output back in a new request
> **Key points:** A, C and D; the model only shows intent.
>
> **A, C and D.** B is false: the model only emits the call, and the application executes it and returns the output, resending all prior messages because the model has no memory between requests.

## Flashcards

> [!card]- What is memory, for an agent?
> Information that can be retained or retrieved to guide decisions.

> [!card]- What is working memory, as implemented in an LLM agent?
> The chat history continuously fed back to the LLM.

> [!card]- Which kind of memory is an agent's log of its actions and their outcomes?
> Episodic memory.

> [!card]- How can an LLM agent implement semantic memory?
> Query an external database, or use knowledge stored in the weights.

> [!card]- Which kind of memory covers how to perform skills, such as stored debugging lessons?
> Procedural memory.

> [!card]- What is short-term memory in an LLM agent?
> What is kept from the current episode or session: the conversation or a compressed version.

> [!card]- What is long-term memory in an LLM agent?
> What is kept across sessions in an external store and retrieved when relevant.

> [!card]- What is context rot?
> As tokens in the context window increase, the model's ability to recall information from it decreases.

> [!card]- What does truncation do to short-term memory?
> Cuts all content beyond a fixed token limit.

> [!card]- Which short-term memory strategy selectively removes content judged less useful, for example keeping only N messages?
> Trimming.

> [!card]- What does trimming require that truncation does not?
> Deciding what is relevant enough to keep.

> [!card]- What does note-taking store as short-term memory?
> Structured notes: important facts, decisions, progress and constraints.

> [!card]- Why does note-taking need human effort even when code writes the notes?
> Someone must decide which facts count as relevant.

> [!card]- Give two advantages of long-term memory in an external store.
> Continuity across sessions; it holds more than fits in the context.

> [!card]- Give two disadvantages of long-term memory.
> Retrieved memories can be outdated or used in the wrong context; retrieval can fail.

> [!card]- How is context engineering defined?
> Curating what goes into the limited context window from the evolving universe of possible information.

> [!card]- How does context engineering differ from prompt engineering?
> Prompt engineering writes one prompt for one query; context engineering curates the context at every turn of an agent.

> [!card]- What is compaction in Claude Code?
> Summarising a long conversation so the agent continues from the summary.

> [!card]- Why does tool use need human support?
> An LLM only produces text, so it can only show the intent to use a tool.

> [!card]- Name the five steps of making tools usable by an agent.
> Tool creation, tool definition, tool selection and learning, tool calling, tool output processing.

> [!card]- Why is documentation essential when creating a tool for an LLM?
> The model never sees the code; name and description are its whole interface.

> [!card]- Why does Lab 3's `route_to` return the list of valid rooms for an unknown room?
> So the model can correct its call on the next try.

> [!card]- What is native function calling?
> Passing tools as JSON schemas in a separate API argument; the model returns structured tool-call objects.

> [!card]- Why is native tool calling more reliable than describing tools in the prompt?
> The call comes back as a structured object, so code need not find it in free text.

> [!card]- What is protocol-based tool discovery?
> Tools offered through standardised interfaces, discovered at run time, as in MCP.

> [!card]- What are the two ways an LLM can come to select the right tool?
> Infer it from the tool's name and description, or be trained for tool calling.

> [!card]- Name Toolformer's four steps.
> Sample API calls, execute them, filter them, build a dataset and fine-tune.

> [!card]- How does Toolformer decide which sampled tool calls to keep?
> It keeps calls whose results lower the model's loss on predicting the following text.

> [!card]- Why is Toolformer's training data self-supervised?
> No human labels useful calls; the text's own predictability decides.

> [!card]- Name the five steps of the tool calling flow.
> Request with tools, receive tool call, execute on application side, send output back, receive final response.

> [!card]- In the tool calling flow, who executes the tool: the model or the application?
> The application; the model only emits the tool call.

> [!card]- Why does the second request in the tool calling flow include all prior messages?
> The model has no memory between requests.

> [!card]- How does MCP turn N × M integrations into N + M?
> Each application implements MCP once and each tool provider writes one server.

> [!card]- What is MCP often compared to?
> A USB-C port for AI: one connector that fits every device.

> [!card]- In MCP, what does the host contain?
> The AI model, which decides which tool to use, and the MCP client.

> [!card]- What does an MCP server do?
> Exposes tools through MCP and calls the external API behind them.

> [!card]- How is planning defined for an agent?
> Deciding what to do, which tools and information are needed, and in what order to reach a goal.

> [!card]- Why is it hard to build an agent's plan up front?
> Observations are unknown in advance; one like "0 hotels found" forces a new plan.

> [!card]- What is ReAct?
> A prompting technique making an LLM generate reasoning and actions as text, iteratively.

> [!card]- Name the three steps of the ReAct loop.
> Thought, Action, Observation.

> [!card]- In ReAct, what does the Observation step contribute?
> The tool's output, added to the model's context.

> [!card]- How does a ReAct observation differ from a chain-of-thought step?
> An observation is a tool's real output; a chain-of-thought step is the model's own text.

> [!card]- Why did reason-only prompting get the Carlo Rovelli question wrong?
> It found the author but hallucinated the year, with no source to check against.

> [!card]- Why did act-only prompting get the Carlo Rovelli question wrong?
> Without thoughts it never planned the second hop, searching Rovelli himself.

> [!card]- True or false: a short-term memory strategy that keeps more tokens always performs better.
> **False.** Context rot lowers recall as the context grows.

> [!card]- True or false: trimming drops older messages purely because they exceed a fixed token limit.
> **False.** That is truncation; trimming removes what is judged less useful.

> [!card]- True or false: long-term memory in an external store can be updated without retraining the LLM.
> **True.** The store is separate from the model's weights.

> [!card]- True or false: ReAct requires fine-tuning the model.
> **False.** It is a prompting technique.

> [!card]- Multiple selection: which are disadvantages of summarisation as short-term memory? (A) Loses details (B) Can introduce errors (C) Cannot handle long histories (D) Removes the system prompt
> **A and B.** Summaries handle long histories; dropping the system prompt is truncation's risk.

> [!card]- Multiple selection: which components appear in the MCP flow? (A) MCP host (B) MCP client (C) MCP server (D) A reward model
> **A, B and C.** There is no reward model in MCP.

## Links

- **Course:** [[AGAI - Overview|Course overview]]
- **Lab:** [[AGAI-Lab03 - Reasoning, Memory and Tools]] (Coin House: memory strategies, tool schemas, MCP)
- **Lectures:** [[AGAI-L01 - Agents, Multiagent Systems and Agentic AI]] (LLM agents: role, memory, tools, planning; first look at ReAct), [[AGAI-L06b - What Would Make a Chatbot an Agent]] (AI agent as LLM plus harness), [[AGAI-L07b - Reasoning in LLMs]] (reasoning, chain-of-thought), [[AGAI-L09 - Agentic Retrieval]] (RAG and search agents), [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems]] (ReAct in depth, Reflexion, MCP)
- **Concepts:** [[Agent Memory]], [[Tool Calling]], [[Toolformer]], [[Model Context Protocol (MCP)]], [[ReAct]], [[Chain-of-Thought Prompting]], [[LLM Agent]], [[Agent Harness]], [[Retrieval-Augmented Generation]], [[Reflexion]], [[Large Language Models (LLM)]]
- **Source:** Agentic Artificial Intelligence, Lecture 8 (UvA), "Tools, Memory, ReAct", 19 November 2026. Lab 3 notebook (Coin House: memory strategies, tool schemas, MCP).
- **Works cited:** T. Schick et al., "Toolformer: Language models can teach themselves to use tools", NeurIPS 2023. S. Yao et al., "ReAct: Synergizing reasoning and acting in language models", ICLR 2023, https://react-lm.github.io. Anthropic, "Effective context engineering for AI agents", https://www.anthropic.com/research/effective-context-engineering-for-ai-agents. OpenAI, function calling guide, https://developers.openai.com/api/docs/guides/function-calling. Model Context Protocol, https://modelcontextprotocol.io/. FastMCP, https://gofastmcp.com.
