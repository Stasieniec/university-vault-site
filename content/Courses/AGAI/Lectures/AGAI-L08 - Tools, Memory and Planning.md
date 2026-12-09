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
> An LLM is a text predictor that forgets everything between calls and cannot touch the world. This lecture covers the parts of the harness (the code around the model) that fix this: memory, tools and planning. **Memory** is whatever we put back into the prompt: short-term memory is the current conversation, managed by truncating, trimming, summarising or note-taking because the history outgrows the context window and long contexts suffer "context rot"; long-term memory is an external store the agent writes to and retrieves from across sessions. Choosing what goes into the context window is **context engineering**.
>
> **Tools** are functions the agent can call, but the model can only express the *intent* to call one: people must create and document the tool, define it to the model, help it select tools (or train it to, as Toolformer does), execute the call and feed the output back. MCP standardises the connection between applications and tools. **Planning** combines reasoning, memory and tools to decide what to do and in what order; since plans break on unexpected observations, ReAct interleaves thoughts, actions and observations.
>
> It feeds the final exam, whose format is not announced; there is no mock exam for it yet.

## What memory means for an LLM agent

An LLM has no memory of its own. Each call sees only the messages sent with it, so anything the agent should "remember" has to be put back into the prompt by the code around the model. Memory is therefore something we engineer.

> [!definition] Memory
> Information that can be retained or retrieved to guide decisions.

Four kinds of memory, borrowed from human cognition, each have an implementation in AI agents:

- **Working memory**: information held while it is being used in some activity. In an agent: the chat history that is continuously fed back to the LLM.
- **Episodic memory**: memory of personally experienced events. In an agent: a record of the actions it took and their outcomes.
- **Semantic memory**: general knowledge, meanings and facts, not tied to personal experience. In an agent: querying an external database, or the knowledge stored in the model's weights.
- **Procedural memory**: how to perform skills and actions. In an agent: knowledge stored in the weights, or stored experiences such as Claude Code's Auto Memory or lessons learned while debugging.

A coarser split is by time span:

> [!definition] Short-term and long-term memory
> **Short-term memory**: what is kept from the current episode or session (the conversation so far, or a compressed version of it).
> **Long-term memory**: what the agent keeps across episodes or sessions, in an external store, and retrieves when it is relevant.

[[AGAI-Lab03 - Reasoning, Memory and Tools|Lab 3]] practised it on the **Coin House**, a text version of the Coin Game: one agent moves through a 3 × 3 grid of named rooms (kitchen, study, pantry...), sees only the doors and coin of the room it is in, and has 16 steps to collect red coins and leave blue ones alone.

## Short-term memory: the growing prompt

The simplest short-term memory: start with a prompt, and add every new message (answers, replies, tool results) to the next prompt. The model "remembers" the conversation by rereading all of it on every call.

This runs into two problems:

1. **Size.** The conversation history grows with every step and can exceed the **context window** (the maximum number of tokens the model can take as input). (Outside the lecture: long prompts also cost more and are slower.)
2. **Attention.** Even when everything fits, which information is relevant?

> [!definition] Context rot
> As the number of tokens in the context window increases, the model's ability to accurately recall information from that context decreases.

So more context can mean worse answers.

### Managing what stays in the prompt

**Truncation** cuts the content beyond a fixed (token) limit, keeping the most recent part. It is simple, fast, predictable and bounded. But it loses information indiscriminately and can remove critical instructions: the oldest messages fall out first, and the system prompt is the oldest of all.

**Trimming** selectively removes messages or content judged less useful, for example by keeping only N messages. Lab 3's version keeps the system prompt plus the last N steps: the instructions always stay and older steps go. It preserves more of what matters than truncation, but someone has to decide what counts as relevant, and a fixed rule still loses relevant older information: a door the agent saw ten steps ago is forgotten. Some sources use truncation and trimming interchangeably; in this course trimming means the more structured, relevance-based cut.

**Summarisation** asks the LLM to summarise the history, and the prompt carries the summary plus the latest steps. It keeps task continuity compactly and handles long histories. But a summary loses details, and the LLM can introduce errors into it.

**Note-taking** extracts the important information into **notes**: structured knowledge such as facts, decisions, progress and constraints. It preserves exactly what matters and supports retrieval. Notes can be written by code (in the Coin House: doors found per room, rooms visited, where coins were seen, with no LLM involved) or by the agent itself (Claude Code, below). Either way it needs maintenance and human effort, because someone has to decide which facts count as relevant.

| Strategy | Main advantage | Main risk |
|---|---|---|
| Truncation | simple, bounded | can drop the instructions |
| Trimming | keeps what is judged relevant (the instructions) | requires deciding what is relevant |
| Summarisation | compact, long histories | lost details, errors |
| Note-taking | keeps key facts, retrievable | needs maintenance |

## Long-term memory: a store outside the model

Long-term memory saves information to a database and retrieves it later, in another session.

> [!example] Long-term memory in the Coin House
> The agent works in the same house every day. The doors do not change, and red coins almost always appear in the kitchen or the study. At the end of each day the agent writes records to an external store: the door map, the rooms where coins were seen, and a short lesson written by the LLM ("look in the kitchen first"). At the start of the next day it retrieves the three records of this house whose words overlap most with a query about the house and adds them to its system prompt, so it can walk straight to the right rooms.

The door map and coin rooms are semantic memory. The lesson is harder to place: the four-type list puts stored lessons (such as debugging lessons) under procedural memory, as know-how for acting. Lab 3 calls its lesson episodic memory, a reflection on what happened that day, and Reflexion's stored reflections are called episodic too ([[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems]]), so the course files the same kind of thing in both places.

**Advantages:**
- It supports continuity across sessions.
- It can store more information than fits in the current context.
- If stored externally, it can be updated without retraining the LLM.

**Disadvantages:**
- Retrieved memories may be outdated, or used in the wrong context. In Lab 3 the house is renovated on day 4 (new doors, red coins now in the pantry and laundry), but the agent remembers the old house. The store also holds records about another house; retrieval filters them out by house, but an unfiltered ranking returns them.
- Searching for and selecting the relevant memories can fail.

Retrieving from an external store to inform generation is the idea behind [[Retrieval-Augmented Generation|retrieval-augmented generation (RAG)]], the topic of [[AGAI-L09 - Agentic Retrieval|Lecture 9]].

## Context engineering

All of this is one problem: what goes into the prompt at each step. For a single question, writing a good prompt is **prompt engineering**. An agent runs many turns, and at each one a growing pool of things *could* go into the context: documents, tool definitions, memory files, instructions, domain knowledge, the message history, tool results. Something has to choose.

> [!definition] Context engineering (Anthropic)
> The art and science of curating what will go into the limited context window from that constantly evolving universe of possible information.

The aim, in Anthropic's words: "find the smallest set of high-signal tokens that maximize the likelihood of your desired outcome."

```mermaid
flowchart LR
  P[possible context] -->|curation| W[context window]
  W --> M[LLM]
  M --> A[assistant message]
  M --> T[tool call]
  T --> R[tool result]
  R -->|added to the pool| P
```

Claude Code, Anthropic's coding agent, uses three techniques that match the strategies above:

- **Compaction**: when the conversation gets long, it is summarised and the agent continues from the summary (summarisation).
- **Structured note-taking**: the agent writes notes to an external store and reads them back when needed (note-taking).
- **Persistent .md files (Auto Memory)**: Markdown files in the project's memory folder that survive across sessions (long-term memory).

## Tools: how an agent acts

> [!definition] Tool
> A function that an AI agent can call, for example web search, a calculator, a code interpreter, or an operation over a database.

Tools let an agent retrieve information and take actions beyond generating text. Reasoning lets an agent think and plan; tools let it **act**.

The catch is that an LLM only produces text. It can only *show the intent* to use a tool, by writing something that names a tool and its arguments. Everything else needs human engineering, in five steps (see [[Tool Calling]]):

1. **Tool creation**: how to implement and document a tool so an LLM can use it.
2. **Tool definition**: how to make the agent aware of which tools exist.
3. **Tool selection and learning**: how the agent reasons about which tool to use.
4. **Tool calling**: parsing the model's tool call and executing it.
5. **Tool output processing**: feeding the result back into the LLM as a message.

### Tool creation: the documentation is the interface

Writing code for people to use is different from writing a function for an LLM to use. A programmer can read the code; the LLM never does. It sees only the tool's name, its description and its argument descriptions. So documentation is essential.

> [!example] A good and a bad tool (Lab 3)
> The good version:
> ```python
> def route_to(room: str) -> str:
>     """Compute the shortest route from your current room to another room, using only existing doors.
>     Does not move you and does not use a step: call move() for each step of the route.
>
>     Args:
>         room: the name of the target room, e.g. 'pantry' or 'living room'
>
>     Returns:
>         The moves to make, e.g. 'go east; go south', or an explanation if the room is unknown.
>     """
>     if room not in ROOMS:
>         return f"Unknown room '{room}'. Rooms: {', '.join(ROOMS)}."
>     ...
> ```
> The bad version does exactly the same thing:
> ```python
> def rt(r: str) -> str:
>     return route_to(r)
> ```

The good version starts with a descriptive name: `route_to(room)` says what it does, `rt(r)` says nothing. Its docstring tells the model what the tool does, what it does *not* do (it does not move you or use a step), what the argument means with examples of valid values, and what comes back, including the failure case. It also returns an informative message for an unknown room, listing the valid rooms, so the model can correct itself on the next call. From `rt(r)` the model has to guess all of this from two letters.

### Tool definition: telling the model a tool exists

There are three ways to make the model aware of a tool.

**Describe it in the (system) prompt.** The old way:

```text
You have access to the following tools:
1. search_web(query: string)
   Searches the internet for information
```

The model then writes its call as text (for example a JSON object), which our code must find and parse. Every part can go wrong: no JSON, a tool that does not exist, a missing argument.

**Native function (tool) calling.** Define each tool as a **JSON schema** and pass it to the LLM API as a separate argument (`tools=...`). The model (outside the lecture: trained for this format) answers with a structured tool-call object instead of free text. This is what Lab 3 used. Two separate examples show the two sides. A tool definition, for a horoscope tool:

```python
tools = [{
    "type": "function",
    "name": "get_horoscope",
    "description": "Get today's horoscope (...)",
    "parameters": {
        "type": "object",
        "properties": {
            "sign": {"type": "string", "description": "An astrological sign (...)"}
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
    "function": {"name": "get_weather", "arguments": "{\"location\":\"Amsterdam\"}"}
}]
```

The `arguments` field is a JSON *string*, which the application still has to parse; the `id` lets the application say which call a result answers.

**Protocol-based tool discovery.** Tools are made available through standardised interfaces and external systems, and the agent discovers them at run time. This is what MCP does (below).

### Tool selection and learning: Toolformer

How does an LLM pick the right tool, and the right arguments? Either it **infers** this from the tool's name and description (which is why documentation matters), or we **train** a model specifically to be good at tool calling. An influential example of the second is [[Toolformer]] (Schick et al., NeurIPS 2023), "Language models can teach themselves to use tools". It builds its own training data in four steps:

1. **Sample API calls.** Give the model a few examples of how to use the available tools, then let it generate candidate tool calls at appropriate positions in existing text.
2. **Execute API calls.** Run the candidate calls with the actual external tools and collect their results.
3. **Filter API calls.** Compare the model's loss on predicting the text that follows, with and without the tool result. Keep only the calls that improved its ability to predict the text.
4. **Construct a self-supervised dataset and fine-tune.** Insert the kept calls and their results into the training text, then fine-tune the model on it.

The trick is in step 3: no human labels which calls are useful. A call is useful if knowing its result makes the following words easier to predict. A calculator call inserted before "...so the total is 1,450 euros" helps; a Wikipedia search inserted before "Hello" does not. That makes the data **self-supervised**: the text supervises itself. (Outside the lecture: the paper compares the call with its result against the better of no call and the call without its result, so it is the result itself that has to help.)

### Tool calling and output processing

Once the model has emitted a tool call, code must pass the arguments and execute the function. In Lab 3's `execute_tool_call`, the core is one line:

```python
str(tools[tool_name](**arguments))
```

`tools` is a dictionary from tool names to function objects, so `tools[tool_name]` looks up the function the model named; `**arguments` unpacks the parsed arguments as keyword arguments; `str(...)` turns the result into text the model can read. Around this line the lab's code checks that the tool exists and that no argument is missing or unknown, and returns any error to the model as the tool result instead of crashing.

The full **tool calling flow** (from OpenAI's function-calling guide):

1. Make a request to the model with the tools it could call.
2. Receive a tool call from the model.
3. Execute code on the application side, with input from the tool call.
4. Make a second request to the model with the tool output.
5. Receive a final response from the model (or more tool calls).

```mermaid
sequenceDiagram
  participant A as Application
  participant M as Model
  A->>M: 1. tool definitions get_weather(location) and the question What is the weather in Paris?
  M->>A: 2. tool call get_weather("paris")
  Note over A: 3. run get_weather("paris"), result temperature 14
  A->>M: 4. all prior messages plus the result
  M->>A: 5. final response It is currently 14°C in Paris
```

Step 4 sends *all prior messages* again, because the model has no memory between the two requests: this is short-term memory at work. If the model answers step 4 with another tool call, the loop repeats.

## MCP: one standard connection between applications and tools

The integration problem: there are $N$ LLM applications and $M$ tools. If every application writes its own integration for every tool, that is $N \times M$ pieces of glue code. Building an assistant that reaches Google Calendar, Slack, Microsoft Teams and GitHub would mean learning each API's authentication mechanism and request format.

The [[Model Context Protocol (MCP)|Model Context Protocol (MCP)]], an open standard released in November 2024 (outside the lecture: by Anthropic), standardises how an LLM connects to tools. It is called the "USB-C port of AI" (one connector that fits every device). Tool providers such as Slack or Google write one **MCP server**, and any application that speaks MCP can use it, so each side implements the protocol once, which brings the count down to $N + M$.

An **MCP server** is a program that exposes some functionality (for example Slack's) through the protocol. Writing one is short; with the FastMCP library a tool is a documented Python function with a decorator:

```python
from fastmcp import FastMCP

mcp = FastMCP("Demo")

@mcp.tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b

if __name__ == "__main__":
    mcp.run()
```

The flow involves an **MCP host** (the AI application), which contains the **AI model** (decides which tool to use) and an **MCP client** (talks MCP), and an **MCP server** that exposes tools (such as `send_slack_message` or `get_calendar_events`) in front of an external API:

```mermaid
sequenceDiagram
  participant U as User
  participant H as MCP host (model + MCP client)
  participant S as MCP server
  participant X as External API
  U->>H: request
  H->>S: discover tools (tools/list)
  S->>H: tool descriptions
  Note over H: the model decides which tool to use
  H->>S: call tool (tools/call)
  S->>X: execute request (call the API)
  X->>S: result
  S->>H: result
  H->>U: response
```

This is protocol-based tool discovery: the host learns which tools exist by asking the server, instead of having them written into its code. MCP is treated in more depth in [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems|Lecture 10]].

## Planning: putting reasoning, memory and tools together

With reasoning ([[Chain-of-Thought Prompting|chain-of-thought]], see [[AGAI-L07b - Reasoning in LLMs|Lecture 7]]), memory and tools in place, a new question comes up: how does an agent decide which sequence of tools to use and which information to retrieve to achieve a goal? That is planning.

> [!definition] Planning
> Deciding what to do, which tools and information are needed, and in what order, to achieve a goal.

> [!example] Book a hotel in Paris for at most 20 euros a night
> An agent might plan to:
> 1. Retrieve the user's budget and preferences from memory.
> 2. Search for hotels in Paris.
> 3. Retrieve hotel prices, locations and ratings.
> 4. Compare the options against the user's preferences.
> 5. Present the best options.
> 6. Book the selected hotel after receiving the user's authorisation.

Why is it hard to build this plan up front? Because the agent does not know what its actions will return. Running the task step by step:

| Stage | Agent's activity |
|---|---|
| Reasoning | I need to find hotels in Paris. |
| Action | Call the hotel search API. |
| Observation | 10 hotels and their prices. |
| Reasoning | I need to filter hotels under 20 euros. |
| Action | Call a filtering or search tool. |
| Observation | **0 suitable hotels.** |
| Reasoning | **I should look outside the city of Paris.** |
| Action | Retrieve hotels in nearby cities. |
| Observation | The best options. |
| Final answer | Present suitable hotels. |

The fixed plan had no step for "nothing fits": zero hotels forces a revision mid-task. So planning has to be interleaved with acting and observing, and no plan written up front can foresee every observation.

## ReAct: reasoning and acting in a loop

An LLM agent uses natural language to reason, act and observe. [[ReAct]] (Yao et al., "ReAct: Synergizing reasoning and acting in language models", ICLR 2023) turns this into a method.

> [!definition] ReAct
> A **prompting technique** that enables language models to generate both verbal reasoning (text) and actions (text), iteratively. Agents are instructed to perform an iterative loop: **Thought, Action, Observation**.

Each part of the loop brings in one ability:

- **Thought** forces the model to think in multiple steps, as in chain-of-thought.
- **Action** is text that interacts with external tools.
- **Observation** puts the tool's output into the LLM's context.

Being a prompting technique, it needs no training. (Outside the lecture: the ReAct paper shows the model a few examples of the loop in the prompt.)

### Why both halves are needed

Take one multi-hop question from HotpotQA (a question-answering benchmark whose questions need facts from several Wikipedia pages): *"Seven Brief Lessons on Physics was written by an Italian physicist that has worked in France since what year?"* The correct answer is 2000. Four ways to answer it:

**Standard prompting** (just answer): "1986". Wrong: a guess.

**Reason only** ([[Chain-of-Thought Prompting|chain-of-thought]], "Let's think step by step"): "Seven Brief Lessons on Physics was written by Carlo Rovelli. Carlo Rovelli has worked in France since 1990." Answer: 1990. Wrong. Reasoning over the model's own knowledge finds the author, but the year comes from its parameters with nothing to check it against, so it is made up.

**Act only** (call tools, no thoughts): Search[Seven Brief Lessons on Physics] returns the book's Wikipedia page (a short book by the Italian physicist Carlo Rovelli, originally published in Italian...). Lookup[Carlo Rovelli] returns the same sentence again. Finish[1983]. Wrong. The actions reach real information, but without thoughts the agent never works out that it should search for Rovelli himself. (Outside the lecture: Lookup searches the current page, here the book's.)

**ReAct**:
> **Thought 1:** I need to search Seven Brief Lessons on Physics, find its author, then find when the author has worked in France since.
> **Act 1:** Search[Seven Brief Lessons on Physics]
> **Obs 1:** ...a short book by the Italian physicist Carlo Rovelli...
> **Thought 2:** The author of Seven Brief Lessons on Physics is Carlo Rovelli. I need to search Carlo Rovelli next and find when he has worked in France since.
> **Act 2:** Search[Carlo Rovelli]
> **Obs 2:** Carlo Rovelli is an Italian theoretical physicist and writer who has worked in Italy, the United States and, since 2000, in France...
> **Thought 3:** Carlo Rovelli has worked in France since 2000. So the answer is 2000.
> **Act 3:** Finish[2000]

Correct. The thoughts decompose the question and pick the next action; the observations ground the next thought in retrieved facts. Reasoning alone hallucinates, acting alone has no plan.

ReAct is also the hotel example above: the Reasoning, Action, Observation rows are its loop. ReAct in depth, and reflection (an agent critiquing its own failed attempt, as in [[Reflexion]]), come in [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems|Lecture 10]].

## What to be able to answer

- The four memory types and their agent implementations; short-term against long-term memory.
- Why the full history is a problem (context window, context rot), and truncation, trimming, summarisation and note-taking with one advantage and one risk each.
- Long-term memory's advantages and disadvantages, with the Coin House example; context engineering and Claude Code's three techniques.
- Why an LLM can only show the intent to use a tool, and the five steps of tool use.
- What makes good tool documentation; the three ways to define a tool; reading a JSON tool schema and tool-call object.
- Toolformer's four steps and why its data is self-supervised.
- The five-step tool calling flow, and what `str(tools[tool_name](**arguments))` does.
- The N × M problem, MCP host, client and server, and the MCP flow.
- Planning, why plans are hard to fix up front, and ReAct's loop on the Rovelli question against standard, reason-only and act-only prompting.

Full model answers are in the exam questions below.

## Exam questions

> [!exam]- (a) Distinguish short-term from long-term memory in an LLM agent. (b) Give two reasons why keeping the full conversation history in the prompt is a problem. (c) Describe truncation, trimming, summarisation and note-taking, with one advantage and one disadvantage of each. (10 points)
> **Key points:** short-term: the current session's conversation, possibly compressed; long-term: kept across sessions in an external store, retrieved when relevant; the history can exceed the context window, and context rot means more tokens give worse recall; truncation cuts at a token limit (bounded, can drop instructions); trimming removes what is judged less useful, e.g. keeps the system prompt plus the last N turns (needs a relevance rule, drops older facts); summarisation and note-taking compress (compact, but lose details or add errors, or need maintenance).
>
> (a) Short-term memory is what the agent keeps from the current episode or session: the conversation so far, or a compressed version of it, sent back to the model with every call. Long-term memory is what the agent keeps across episodes or sessions, in an external store such as a database, and retrieves when it is relevant.
>
> (b) The history grows with every step and can exceed the context window. Even when it fits, the model's attention is a problem: context rot means that as the number of tokens in the context grows, the model's ability to accurately recall information from it decreases. So more context can make the agent worse.
>
> (c) **Truncation** cuts everything beyond a token limit. It is simple, fast, predictable and guarantees a bounded context, but it loses information indiscriminately and can remove critical instructions such as the system prompt. **Trimming** selectively removes content judged less useful, for example keeping the system prompt plus the last N turns. It preserves the instructions, but someone has to decide what is relevant, and relevant older facts can still go. **Summarisation** asks the LLM to summarise the history. It keeps task continuity compactly and handles long histories, but loses details and can introduce errors. **Note-taking** extracts important information into structured notes (facts, decisions, progress, constraints), written by code or by the agent. It preserves what matters and supports retrieval, but requires maintenance and human effort to decide what is relevant.

> [!exam]- (a) Explain the four kinds of memory borrowed from human cognition and how each is implemented in an AI agent. (b) Give two advantages and two disadvantages of long-term memory, illustrated with an example. (10 points)
> **Key points:** working, episodic, semantic, procedural with their agent implementations (procedural includes stored lessons); long-term memory: continuity, more than fits, updates without retraining; but outdated or misplaced memories, failed retrieval; Coin House renovation as outdated memory.
>
> (a) **Working memory** is information held while it is used in an activity; in an agent it is the chat history continuously fed back to the LLM. **Episodic memory** is memory of personally experienced events; an agent keeps track of the actions it took and their outcomes. **Semantic memory** is general knowledge and facts not tied to experience; an agent queries an external database, or relies on knowledge stored in its weights. **Procedural memory** is knowing how to perform skills; it lives in the weights, or in stored experiences such as Claude Code's Auto Memory files or lessons learned while debugging. (Lab 3 calls its own daily lesson episodic, a reflection on what happened.)
>
> (b) Long-term memory supports continuity across sessions, can store more than fits in the context, and if stored externally can be updated without retraining the model. But retrieved memories may be outdated or used in the wrong context, and searching for the relevant memories can fail. In Lab 3's Coin House, the agent stores the door map and the rooms where coins appeared, plus a short lesson, at the end of each day, and retrieves the most similar records the next morning, so it goes straight to the kitchen and study. When the house is renovated on day 4 (new doors, red coins now in the pantry and laundry), the remembered door map and coin rooms are outdated and send the agent the wrong way.

> [!exam]- (a) Why does tool use need human support, if the LLM decides which tool to call? (b) Name and explain the five steps of making a tool usable by an agent. (c) What makes a tool well documented for an LLM? (10 points)
> **Key points:** an LLM only produces text, so it can only show the intent to use a tool; creation, definition, selection and learning, calling, output processing; the LLM sees only the name, description and arguments, never the code; a good tool has a descriptive name, says what it does and does not do, gives valid argument values and the return value, and returns informative errors.
>
> (a) The model only generates text. It can express the intent to use a tool, by writing a tool call, but cannot execute anything. Code written by people must make the tool available, run it and return the result.
>
> (b) **Tool creation:** implementing the function and documenting it so an LLM can use it. **Tool definition:** making the agent aware of which tools exist, through the prompt, a JSON schema passed to the API, or protocol-based discovery. **Tool selection and learning:** the agent reasoning about which tool to use and with which arguments, from names and descriptions or through training (Toolformer). **Tool calling:** parsing the model's tool call and executing the function with its arguments. **Tool output processing:** feeding the result back into the LLM as a message so it can continue.
>
> (c) The LLM never sees the code; the name and docstring are its whole interface. A good tool has a descriptive name, says what it does and what it does not do (Lab 3's `route_to` does not move the agent or use a step), describes each argument with examples of valid values, says what it returns including the failure case, and returns informative errors (an unknown room comes back with the list of valid rooms) so the model can correct itself. The undocumented `rt(r)` does the same thing but leaves the model guessing.

> [!exam]- (a) Describe the three ways to make an LLM aware of a tool. (b) Describe the five steps of the tool calling flow, using a weather example. (c) What does the line `str(tools[tool_name](**arguments))` do? (10 points)
> **Key points:** prompt description, parsed from free text; native calling: JSON schema in tools=..., structured tool-call object back; protocol-based discovery (MCP); request with tools, tool call back, execute in the application, second request with all prior messages and the output, final response or more calls; look up the function by name, call it with the parsed arguments as keywords, turn the result into text.
>
> (a) The old way describes the tools in the (system) prompt, for example "You have access to the following tools: 1. search_web(query: string)...", and the model writes its call as text that our code must find and parse. With native function calling, each tool is defined as a JSON schema (name, description, parameters with types and descriptions) passed to the API as a separate `tools=...` argument; the model returns a structured tool-call object with an id, the function name and the arguments as a JSON string. With protocol-based discovery, tools are offered through a standard interface such as MCP, and the application asks a server which tools it has.
>
> (b) (1) The application sends the model the tool definitions, such as `get_weather(location)`, with the user's question "What's the weather in Paris?". (2) The model replies with a tool call, `get_weather("paris")`. (3) The application executes the function on its side and gets `{"temperature": 14}`. (4) It sends a second request with all prior messages plus the tool output. (5) The model gives a final response, "It's currently 14°C in Paris", or asks for more tool calls, in which case the loop repeats.
>
> (c) `tools` is a dictionary mapping tool names to function objects. `tools[tool_name]` looks up the function the model asked for, `(**arguments)` calls it with the parsed arguments as keyword arguments, and `str(...)` turns the result into text that can go back to the model as a message.

> [!exam]- (a) What problem does Toolformer address? (b) Describe its four steps. (c) Why is its training data called self-supervised? (10 points)
> **Key points:** train a model to know when and how to call tools; sample candidate calls in text from a few examples, then execute them with the real tools; keep calls whose results lower the loss on the following text, then fine-tune on the text with those calls; no human labels which calls are useful.
>
> (a) An LLM can select tools by inferring from their names and descriptions, but it can also be trained to be good at tool use. Toolformer (Schick et al., 2023) lets a language model teach itself when to call which tool and with which arguments.
>
> (b) **Sample API calls:** given a few examples of how to use each tool, the model generates candidate tool calls at plausible positions in existing text. **Execute API calls:** the candidates are run with the actual external tools and their results collected. **Filter API calls:** the model's loss on predicting the following text is compared with and without the tool result, and only the calls that improved prediction are kept. **Fine-tune:** the kept calls and their results are inserted into the training text, and the model is fine-tuned on this dataset.
>
> (c) No human labels which tool calls are useful. Usefulness is measured against the text itself: a call is kept if its result makes the following words easier to predict. The supervision signal comes from the data, which is what self-supervised means.

> [!exam]- (a) What problem does the Model Context Protocol solve? (b) Describe the roles of MCP host, client and server, and the flow of one request. (10 points)
> **Key points:** N applications and M tools need N × M integrations, each with its own authentication and requests; MCP is one standard (USB-C port of AI, November 2024), which brings it down to N + M; host: the AI application, with the model (decides which tool) and the client (speaks MCP); server: exposes tools in front of an external API; flow: request, tools/list, tool descriptions, model picks, tools/call, API call, result back, response.
>
> (a) With N LLM applications and M tools, connecting every application to every tool separately needs N × M integrations, each requiring knowledge of that tool's authentication and request format (Google Calendar, Slack, Teams, GitHub). MCP, released in November 2024, standardises how an LLM connects to tools, like a USB-C port: tool providers write one MCP server, applications implement MCP once, and any application can use any server, which brings the count down to N + M.
>
> (b) The MCP host is the AI application. It contains the AI model, which decides which tool to use, and an MCP client, which communicates over the protocol. An MCP server is a program that exposes tools (for example `send_slack_message` or `get_calendar_events`) and calls the external API behind them. The user sends a request to the host; the client asks the server which tools exist (tools/list) and receives their descriptions; the model picks a tool; the client calls it (tools/call); the server executes the request against the external API and gets the result; the result goes back to the host, which answers the user.

> [!exam]- (a) Define planning for an LLM agent, and explain with the Paris hotel example why a plan is hard to build up front. (b) Describe ReAct. (c) Compare standard prompting, reason-only, act-only and ReAct on a multi-hop question. (10 points)
> **Key points:** planning: what to do, which tools and information, in what order, to reach a goal; observations are unknown in advance, and 0 hotels under 20 euros forces a new plan; ReAct: a prompting technique looping Thought (multi-step reasoning), Action (tool call as text), Observation (tool output in context); standard guesses, reason-only hallucinates the year, act-only never plans the second hop, ReAct searches both and answers 2000.
>
> (a) Planning is deciding what to do, which tools and information are needed, and in what order, to achieve a goal. For "book a hotel in Paris for at most 20 euros a night", a plan might be: retrieve the budget and preferences from memory, search hotels, get prices and ratings, compare, present, and book after authorisation. But the agent cannot know what its actions will return. When the filter finds 0 hotels under 20 euros, the fixed plan has no next step; the agent has to reason again ("look outside the city of Paris") and act on that. So planning has to be interleaved with acting and observing.
>
> (b) ReAct (Yao et al., 2023) is a prompting technique that makes a language model generate both verbal reasoning and actions, as text, in an iterative loop of Thought, Action, Observation. The thought makes the model reason in multiple steps, as in chain-of-thought; the action is text that calls an external tool; the observation is the tool's output, added to the model's context for the next thought.
>
> (c) On "Seven Brief Lessons on Physics was written by an Italian physicist that has worked in France since what year?", standard prompting answers 1986, a guess. Reason-only (chain-of-thought) correctly names Carlo Rovelli from its own knowledge, but then states he has worked in France since 1990, a hallucinated fact with nothing to check it against. Act-only searches the book and looks up Rovelli but gets the same sentence back, and without thoughts it never plans to search Rovelli himself, and finishes with 1983. ReAct thinks that it must find the author and then the author's career, searches the book, then searches Carlo Rovelli, reads "since 2000, in France" and answers 2000, correctly. Reasoning gives the plan, acting gives grounded facts.

> [!exam]- Multiple choice: an agent keeps only the most recent messages that fit within 600 tokens, so the oldest ones, including the system prompt, are dropped first. Which strategy is this? (A) Trimming (B) Truncation (C) Summarisation (D) Note-taking
> **Key points:** B; truncation cuts everything beyond a token limit and can remove critical instructions.
>
> **B, truncation.** Trimming would keep what is judged relevant, such as the system prompt plus the last N turns. Summarisation and note-taking compress the history instead of cutting it.

> [!exam]- Multiple choice: which of Claude Code's context engineering techniques corresponds to summarising the history? (A) Compaction (B) Structured note-taking (C) Persistent .md files (Auto Memory) (D) Trimming
> **Key points:** A; compaction summarises a long conversation and continues from the summary.
>
> **A, compaction.** Structured note-taking matches note-taking, Auto Memory files are long-term memory, and trimming is a short-term strategy that Claude Code's list does not name.

> [!exam]- Multiple choice: an agent's chat history, continuously fed back to the LLM, implements which kind of memory? (A) Episodic (B) Semantic (C) Working (D) Procedural
> **Key points:** C; working memory is information held while it is being used.
>
> **C, working memory.** Episodic would be a record of past actions and outcomes, semantic general facts, procedural know-how for skills.

> [!exam]- Multiple choice: in Toolformer, which tool calls are kept for fine-tuning? (A) Calls a human annotator marked as correct (B) Calls whose result lowers the model's loss on the following text (C) Calls that executed without an error (D) All calls the model sampled
> **Key points:** B; filtering compares loss with and without the tool result.
>
> **B.** Toolformer is self-supervised: there is no annotator, and a call that runs fine but does not help predict the following text is dropped.

> [!exam]- Multiple selection: which statements about native tool calling are true? (A) Tools are passed to the API as JSON schemas in a separate argument (B) The model executes the tool itself (C) The model returns a structured tool-call object (D) The application must send the tool output back in a new request
> **Key points:** A, C and D; the model only shows intent.
>
> **A, C and D.** B is false: the model only emits the call, and the application executes it and returns the output.

## Flashcards

> [!card]- What is memory, for an agent?
> Information that can be retained or retrieved to guide decisions.

> [!card]- Why must an LLM agent's memory be engineered?
> The model sees only the messages sent with each call; it remembers nothing between calls.

> [!card]- What is working memory, as implemented in an LLM agent?
> The chat history continuously fed back to the LLM.

> [!card]- What is episodic memory, as implemented in an LLM agent?
> A record of the actions the agent took and their outcomes.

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

> [!card]- What is the name for a model's recall getting worse as its context grows?
> Context rot.

> [!card]- Why is keeping the whole conversation in the prompt a problem even when it fits?
> Context rot: recall from the context drops as it grows.

> [!card]- What does truncation do to short-term memory?
> Cuts all content beyond a fixed token limit.

> [!card]- Which short-term memory strategy selectively removes content judged less useful, for example keeping only N messages?
> Trimming.

> [!card]- Why can truncation be worse than trimming?
> Truncation drops content indiscriminately and can remove the system prompt; trimming always keeps it.

> [!card]- What does trimming require that truncation does not?
> Deciding what is relevant enough to keep.

> [!card]- Which short-term memory strategy asks the LLM to summarise the history?
> Summarisation.

> [!card]- What is the main risk of summarising the history with the LLM?
> Details are lost, and the summary can introduce errors.

> [!card]- What does note-taking store as short-term memory?
> Structured notes: important facts, decisions, progress and constraints.

> [!card]- Why does note-taking need human effort even when code writes the notes?
> Someone must decide which facts count as relevant.

> [!card]- Give two advantages of long-term memory in an external store.
> Continuity across sessions; it holds more than fits in the context.

> [!card]- Why can externally stored long-term memory be updated cheaply?
> It is separate from the weights, so no retraining is needed.

> [!card]- Give two disadvantages of long-term memory.
> Retrieved memories can be outdated or used in the wrong context; retrieval can fail.

> [!card]- How is context engineering defined?
> Curating what goes into the limited context window from the evolving universe of possible information.

> [!card]- What is the name for curating what enters an agent's context window at each turn?
> Context engineering.

> [!card]- What does good context engineering aim for, in Anthropic's words?
> The smallest set of high-signal tokens that maximise the likelihood of the desired outcome.

> [!card]- How does context engineering differ from prompt engineering?
> Prompt engineering writes one prompt for one query; context engineering curates the context at every turn of an agent.

> [!card]- What is compaction in Claude Code?
> Summarising a long conversation so the agent continues from the summary.

> [!card]- What is Claude Code's Auto Memory?
> Persistent Markdown files that keep memory across sessions.

> [!card]- What is a tool for an AI agent?
> A function the agent can call, such as web search, a calculator or a code interpreter.

> [!card]- Why does tool use need human support?
> An LLM only produces text, so it can only show the intent to use a tool.

> [!card]- Name the five steps of making tools usable by an agent.
> Tool creation, tool definition, tool selection and learning, tool calling, tool output processing.

> [!card]- Why is documentation essential when creating a tool for an LLM?
> The model never sees the code; name and description are its whole interface.

> [!card]- Why does Lab 3's `route_to` return the list of valid rooms for an unknown room?
> So the model can correct its call on the next try.

> [!card]- What was the old way of telling an LLM which tools exist?
> Describing them explicitly in the (system) prompt.

> [!card]- What is native function calling?
> Passing tools as JSON schemas in a separate API argument; the model returns structured tool-call objects.

> [!card]- Why is native tool calling more reliable than describing tools in the prompt?
> The call comes back as a structured object, so code need not find it in free text.

> [!card]- What is protocol-based tool discovery?
> Tools offered through standardised interfaces and external systems, discovered at run time, as in MCP.

> [!card]- In a native tool-call object, in what form are the arguments?
> A JSON string the application must parse.

> [!card]- What are the two ways an LLM can come to select the right tool?
> Infer it from the tool's name and description, or be trained for tool calling.

> [!card]- Name Toolformer's four steps.
> Sample API calls, execute them, filter them, build a dataset and fine-tune.

> [!card]- How does Toolformer decide which sampled tool calls to keep?
> It keeps calls whose results lower the model's loss on predicting the following text.

> [!card]- Why is Toolformer's training data self-supervised?
> No human labels useful calls; the text's own predictability decides.

> [!card]- In `str(tools[tool_name](**arguments))`, what is `tools`?
> A dictionary mapping tool names to function objects.

> [!card]- Name the five steps of the tool calling flow.
> Request with tools, receive tool call, execute on application side, send output back, receive final response.

> [!card]- Why does the second request in the tool calling flow include all prior messages?
> The model has no memory between requests.

> [!card]- What integration problem does MCP address?
> N applications and M tools would need N × M separate integrations.

> [!card]- How does MCP turn N × M integrations into N + M?
> Each application implements MCP once and each tool provider writes one server.

> [!card]- What is MCP often compared to?
> A USB-C port for AI: one connector that fits every device.

> [!card]- What is an MCP server?
> A program that exposes a service's functionality, such as Slack's, through MCP.

> [!card]- In MCP, what does the host contain?
> The AI model, which decides which tool to use, and the MCP client.

> [!card]- Which MCP request asks a server which tools it has?
> tools/list.

> [!card]- Which MCP request calls a tool on a server?
> tools/call.

> [!card]- How is planning defined for an agent?
> Deciding what to do, which tools and information are needed, and in what order to reach a goal.

> [!card]- Why is it hard to build an agent's plan up front?
> Observations are unknown in advance; one like "0 hotels found" forces a new plan.

> [!card]- What is ReAct?
> A prompting technique making an LLM generate reasoning and actions as text, iteratively.

> [!card]- Name the three steps of the ReAct loop.
> Thought, Action, Observation.

> [!card]- In ReAct, what does the Thought step contribute?
> Multi-step reasoning, as in chain-of-thought.

> [!card]- In ReAct, what does the Action step contribute?
> Text that calls an external tool.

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

> [!card]- True or false: with native tool calling, the model executes the function and returns its result.
> **False.** The model returns a tool call; the application executes it.

> [!card]- True or false: Toolformer needs humans to label which tool calls are useful.
> **False.** It filters calls by whether their results lower the loss on following text.

> [!card]- True or false: long-term memory in an external store can be updated without retraining the LLM.
> **True.** The store is separate from the model's weights.

> [!card]- True or false: ReAct requires fine-tuning the model.
> **False.** It is a prompting technique.

> [!card]- Multiple selection: which are disadvantages of summarisation as short-term memory? (A) Loses details (B) Can introduce errors (C) Cannot handle long histories (D) Removes the system prompt
> **A and B.** Summaries handle long histories; dropping the system prompt is truncation's risk.

> [!card]- Multiple selection: which are steps of Toolformer? (A) Sample candidate API calls in text (B) Execute them with the real tools (C) Ask humans to rank them (D) Fine-tune on text with the kept calls
> **A, B and D.** C is wrong: filtering uses the model's loss.

> [!card]- Multiple selection: which components appear in the MCP flow? (A) MCP host (B) MCP client (C) MCP server (D) A reward model
> **A, B and C.** There is no reward model in MCP.

## Links

- **Course:** [[AGAI - Overview|Course overview]]
- **Lab:** [[AGAI-Lab03 - Reasoning, Memory and Tools]] (Coin House: memory strategies, tool schemas, MCP)
- **Lectures:** [[AGAI-L01 - Agents, Multiagent Systems and Agentic AI]] (LLM agents: role, memory, tools, planning; first look at ReAct), [[AGAI-L06b - What Would Make a Chatbot an Agent]] (AI agent as LLM plus harness), [[AGAI-L07b - Reasoning in LLMs]] (reasoning, chain-of-thought), [[AGAI-L09 - Agentic Retrieval]] (RAG and search agents), [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems]] (ReAct in depth, Reflexion, MCP)
- **Concepts:** [[Agent Memory]], [[Tool Calling]], [[Toolformer]], [[Model Context Protocol (MCP)]], [[ReAct]], [[Chain-of-Thought Prompting]], [[LLM Agent]], [[Agent Harness]], [[Retrieval-Augmented Generation]], [[Reflexion]], [[Large Language Models (LLM)]]
- **Source:** Agentic Artificial Intelligence, Lecture 8 (UvA), "Tools, Memory, ReAct", 19 November 2026. Lab 3 notebook (Coin House: memory strategies, tool schemas, MCP).
- **Works cited:** T. Schick et al., "Toolformer: Language models can teach themselves to use tools", NeurIPS 2023. S. Yao et al., "ReAct: Synergizing reasoning and acting in language models", ICLR 2023, https://react-lm.github.io. Anthropic, "Effective context engineering for AI agents", https://www.anthropic.com/research/effective-context-engineering-for-ai-agents. OpenAI, function calling guide, https://developers.openai.com/api/docs/guides/function-calling. Model Context Protocol, https://modelcontextprotocol.io/. FastMCP, https://gofastmcp.com.
