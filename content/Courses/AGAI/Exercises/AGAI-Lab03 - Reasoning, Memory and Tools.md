---
type: exercise
course: 5204AGAI6Y
week: 4
source: "Lab 3 notebook (werkcollege, 18 Nov 2026)"
concepts:
  - "[[LLM Agent]]"
  - "[[Chain-of-Thought Prompting]]"
  - "[[In-Context Learning]]"
  - "[[Self-Consistency]]"
  - "[[Self-Refine]]"
  - "[[Tree of Thoughts]]"
  - "[[Agent Memory]]"
  - "[[Partial Observability]]"
  - "[[Bag of Words]]"
  - "[[Tool Calling]]"
  - "[[Multi-Armed Bandit]]"
  - "[[Model Context Protocol (MCP)]]"
status: complete
---

# AGAI-Lab03: Reasoning, Memory and Tools

> [!abstract] In short
> An [[Large Language Models (LLM)|LLM]] can read a description of a house perfectly and still walk through a door that does not exist. The lab tries three ways to make it a reliable [[LLM Agent|agent]] in the Coin House: prompting techniques ([[Chain-of-Thought Prompting|chain-of-thought]] and relatives) to keep track of where it is; memory, meaning what we put in the prompt, including long-term memories that go stale; and tools that hand routing and coin-finding to code, offered through the [[Model Context Protocol (MCP)|Model Context Protocol]].
>
> Practises [[AGAI-L07b - Reasoning in LLMs|Lecture 7b]] (Part I) and [[AGAI-L08 - Tools, Memory and Planning|Lecture 8]] (Parts II and III). There is no mock exam for the final yet.

> [!warning] What depends on the run
> This note contains no LLM run results: they depend on the model, its version and the run. Where an answer needs your output, the note says what the design predicts, why, and what to look for. The handed-out `call_llm` sets the temperature to 1.0 for every call, so every answer is sampled and reruns differ; identical requests within a session are replayed from a cache.

## The Coin House

One agent (red) moves through a $3 \times 3$ house of nine named rooms; a few doors are missing, so routes are not always straight. Rewards are the Coin Game's ([[AGAI-Lab02 - Learning Agents|Lab 2]]): the agent's coins are red, the absent housemate's blue; any coin gives the agent +1, and a blue one costs the housemate −2. Commands and observations are text ("You are in the kitchen. Doors lead west (hallway), south (living room)."); an invalid command still uses one of the 16 steps.

## Part I: prompting techniques for planning

**Open-loop planning:** the model reads the whole house once and writes the full plan (`PLAN: go east; go south; take red coin`), which code executes without feedback, so the test isolates the model's reasoning. Twelve tasks, four of each type: **short** (2 or 3 moves, no longer than on an empty grid), **detour** (the straight route is blocked; 5 to 7 moves) and **temptation** (a blue coin next to the start). A plan fails by its first error: no plan line (parse error), walking through a missing door (no door), taking the red coin where it is not (wrong room), taking the blue coin, or never taking the red coin (stops short).

| technique | idea | LLM calls |
|---|---|---|
| direct | ask for the plan only | 1 |
| zero-shot CoT | "Let's think step by step", then the plan | 1 |
| few-shot | solved examples before the task ([[In-Context Learning]]) | 1 |
| few-shot CoT | solved examples with their reasoning | 1 |
| plan-and-solve | understand the problem, list the rooms to pass, then carry out the plan | 1 |
| [[Self-Consistency\|self-consistency]] | sample K CoT answers, take the most frequent | K |
| [[Self-Refine\|self-refine]] | answer, then ask the model to check and correct it | 2 (one round; Lecture 7b: $1 + 2R$) |

> [!question] Q1 (prediction) (a) How often is a ~4B model's direct plan right on a short route (choose: <25%, 25-50%, 50-75%, >75%)? (b) How much will CoT help, on short routes and detours? (c) Other techniques? (d) Does CoT help larger models?

(a) 50-75% is a fair guess: the route is as short as on an empty grid, so the model only has to pick a move order whose doors exist (in one short task only one of three orders is open). (b) Most on detours, where each move must be checked against the doors of the room reached; little on short routes. (c) The table's, [[Tree of Thoughts]], a routing tool. (d) Yes, less where it already succeeds.

> [!question] Q2 (a) How much does CoT improve on direct, per task type, and at what price? (b) Do answers fail on the goal or on keeping track of the state? (c) Why can writing intermediate steps help a model that generates one token at a time?

**(a)** With four tasks per type, one task is 25 percentage points, so a one-task difference can be noise. Expect the clearest gain on detours. The extra cost is the reasoning text: a few hundred tokens against a one-line plan, so several times the tokens and time.

**(b)** Expect mostly lost state: direct answers take the empty-grid route through a missing door; CoT answers go wrong at one step that claims a missing door, and the rest follows it. The goal is rarely the problem.

**(c)** Each token comes from one forward pass with fixed computation. A direct plan must output moves that depend on where the agent is after each earlier move, and those positions are written nowhere. With CoT each intermediate state ("I am in the kitchen; its doors lead west and south") is written down and becomes input the model can attend to ([[Autoregressive Generation|autoregressive generation]]): a chain of short lookups, with more computation in total ([[Test-Time Compute Scaling|test-time compute]]). The flip side: a wrong written step is trusted later.

> [!question] Q3 (a) Which model (llama3.2 3B, gemma4 4B, gemma4 12B) gains most from CoT, and where does the smallest go wrong? (b) Do the results support "CoT is an emergent ability that only helps above a certain size"? What else differs between the models?

**(a)** From your run. Expect little gain for the largest (a ceiling) and possibly none for the smallest, whose CoT invents doors, loses its position or contradicts itself: writing steps down helps only if each step is right.

**(b)** No (emergent: absent in small models, appearing suddenly above some size). Three models, 12 tasks and one sampled run are too few, and the models differ in much more than size: family (Llama against Gemma), training data, recipe, instruction tuning, quantisation. On the UvA API the three are gpt-4.1-nano, gpt-4o-mini and gpt-4o: one vendor, but sizes and training undisclosed. The emergence claim comes from many sizes within one family, where size is the only difference.

> [!question] Q4 (open-ended) Beat zero-shot CoT on its weakest task type with at most 3 LLM calls: (a) the technique and why, (b) success and cost, (c) why it might not generalise.

**(a)** Call 1: list the route's rooms, copying the door line connecting each pair, then the commands. Call 2 (self-refine): replay the plan against the door list and fix the first move without a door. Self-consistency would help only if errors were random; detour errors tend to be systematic (every sample feels the same pull toward the straight route through a missing door), so the vote can lock them in. **(b)** Per type against CoT, 2 calls against 1; one task moves a type's rate by 25 percentage points. **(c)** Four tasks per type, tuned to one model's failures; larger houses mean longer answers and harder checks.

## Part II: memory

Now the house is partially observable ([[Partial Observability]]): the agent sees only the doors and coins of its current room. An LLM has no memory of its own, so [[Agent Memory|memory]] is engineered by choosing what goes into the prompt (**context engineering**): **short-term** within the episode, **long-term** across episodes in an external store. Each step the agent answers `Thought: ...` and `Action: <one command>`.

| strategy | what the prompt holds each step | what is lost |
|---|---|---|
| `none` | system prompt + current observation | everything before |
| `full` | system prompt + every answer and observation | nothing; grows every step |
| `trim` | system prompt + last 4 steps | older steps |
| `truncate` | the newest messages that fit in 600 tokens | the oldest messages, the system prompt first |
| `summary` | system prompt + an LLM summary (asked for at most 80 words, rewritten every 5 steps) + the last answer and the two latest observations | what the summary omits or gets wrong |
| `notes` | system prompt + code-kept notes + current observation | the agent's own reasoning |

The notes (doors per room, last visits, where each coin was seen) are written by a parser from the observations, so they hold only observed facts, stay small (at most nine rooms) and cost no LLM call.

> [!question] Q5 (prediction) (a) Rank the strategies by red coins. (b) Which uses the most tokens; is more context always better?

(a) `notes` first; `trim`, `summary`, `full` close; `none` and `truncate` last (truncate loses the rules that even `none` keeps). (b) `full`; more context is not always better (Q6c).

> [!question] Q6 (a) Which strategy collects the most red coins, which uses the fewest tokens per call? Quote the numbers. (b) What has `truncate` lost by step 12, how does it show, and why is `trim` safer although it keeps less? (c) Did `full` beat `trim`? Two reasons why more context does not always help a small model (window: 4096 tokens). (d) LLM summary or code's notes: which is more accurate, and when prefer a summary?

**(a)** From your run (one sampled episode). Fewest tokens per call: `none`.

**(b)** The system prompt is about 200 tokens and a short step about 70, so after five or six steps ($200 + 6 \times 70 > 600$) everything no longer fits, and `truncate` drops the oldest message: the system prompt. By step 12 it has lost the rules, the answer format, the layout and early doors: invalid commands and moves, possibly blue coins. `trim` cuts by importance (instructions always kept), `truncate` by age, and the instructions are oldest.

**(c)** Facts (the doors of a room visited long ago) are buried in a long transcript and a small model misses them (Lecture 8's **context rot**: the more tokens in context, the worse recall from it); its own wrong thoughts stay in context and get repeated; cost and latency grow. The window is not the issue in 16 steps (`full` stays below 4096 tokens), though it would be in longer episodes.

**(d)** The notes: a parser cannot invent a door, a summary can drop or invent facts. Prefer a summary when no parser can be written (open-ended observations).

### Long-term memory

The agent now works in the same house, Oak Street, every day; doors stay fixed, and red coins mostly appear in the kitchen and the study. At the end of each day it writes records, at the start of the next it retrieves the most relevant ones into its system prompt.

[[AGAI-L08 - Tools, Memory and Planning|Lecture 8]] names four types: **working memory** (the context the model sees now, Part II's short-term memory), **episodic** (a record of the actions taken and their outcomes), **semantic** (facts: here the door map and on how many days coins were seen where) and **procedural** (know-how for acting). Where a lesson the LLM writes each day ("look in the kitchen first") belongs is not settled in the course: Lab 3 stores it as episodic memory (a reflection), and so does Reflexion in Lecture 10, while Lecture 8's list puts stored know-how such as debugging lessons under procedural.

Records about one thing are **consolidated** (one door record per house, updated daily) and stored per house in a **namespace**. Retrieval keeps only the current house's namespace, then ranks those records by [[Bag of Words|bag-of-words]] cosine similarity with a query:

$$\cos(\mathbf q, \mathbf r) = \frac{\mathbf q \cdot \mathbf r}{\lVert \mathbf q \rVert \, \lVert \mathbf r \rVert}$$

where $\mathbf q$ and $\mathbf r$ are the word-count vectors of the query and a record: shared words raise the score, and dividing by the lengths means a short record full of query words scores high.

On day 4 the house is **renovated**: four doors change, red coins move to the pantry and the laundry, and blue coins to the kitchen and the study, the rooms the memory recommends for red.

> [!question] Q7 (a) Did long-term memory help on days 1-3 (red coins and invalid commands per day, against the oracle); are the records correct? (b) Did old memories hurt after the renovation? Find a step that acted on an outdated memory. (c) Without the house filter, which records rank highest, and why?

**(a)** Compare days 2 and 3 (day 1 has no records yet); expect fewer invalid moves and more red coins. The door and coin records are correct for what was observed (code wrote them) but miss unvisited rooms; the LLM lesson can overgeneralise from one sighting.

**(b)** Every record was true when written; now the door map lists removed doors and the coin records point to rooms with blue coins. Look for a move justified by memory and answered "There is no door ...". Counts never decay, so the damage outlasts day 4.

**(c)** The memory also holds fixed records about another house. Against the query "Oak Street: which doors exist from each room, and in which rooms do red coins appear?", the **Elm Street lesson** ("red coins appear in the pantry, so go there first; check which doors exist from each room before you move") scores 0.59, above the code-written records (about 0.25 or less); the LLM-written Oak lesson may come close. It repeats the query's words, and only "oak" separates the houses, one of sixteen query words. Bag of words weighs every word equally, so stores filter by namespace first.

> [!question] Q8 (open-ended) A memory policy that keeps the benefit on days 1-3 but limits the damage after the renovation: (a) the policy and its target, (b) results, (c) what it forgets that might have been useful.

**(a)** Date every fact; count coin sightings over the last 2 days only; drop the LLM lesson; tell the model that observations beat memories. No policy can foresee the renovation, so the measure is how fast a contradicted memory is dropped. **(b)** From your run. **(c)** A short window forgets the long-run pattern. One observation can overwrite a door (deterministic) but is weak evidence about coin rooms (random).

The lab's memory maps onto **LangGraph** (a library that describes an agent as a graph of nodes sharing one state). Short-term: a **checkpointer** saves the state after every node, per **thread** (`thread_id`), so an episode can be resumed: the lab's graph runs 6 steps, stops, and continues when invoked again with the same `thread_id` and only a new `stop_at`, while a new thread starts empty. Long-term: a **store** keeps records in **namespaces** shared across threads.

## Part III: tools and the Model Context Protocol

A **tool** is a function the agent can decide to call ([[Tool Calling]]): the LLM writes a request (name and arguments), our code runs it, and the result goes back into the conversation. Four tools: `move(direction)` and `take_coin(colour)` use a step; `coin_radar()` ("The red coin is in the pantry. ...") and `route_to(room)` (the shortest route, e.g. "go east; go south") do not. Besides the 16 steps, the agent may make at most 30 LLM calls.

> [!question] Q9 (prediction) (a) How often will the LLM call the right tool with valid arguments, with documented tools and with undocumented ones (`mv`, `tk`, `cr`, `rt`)? (b) Will the tool agent beat the best memory strategy?

(a) Nearly all with documentation; fewer without, since `cr` and `rt` reveal nothing. (b) Probably, as the radar and `route_to` remove the hard parts.

**Tool definition.** For an LLM **the docstring is the whole interface**: it never sees the code. The request carries a **schema** per tool: name, description, and a JSON Schema of the arguments (the type and description of each, the description listing valid values, and which are required). The lab's `function_to_schema` builds it by parsing the function's signature and docstring, so each argument gets its own description. The undocumented twin's schema is `{"name": "rt", "description": "", "parameters": {"type": "object", "properties": {"r": {"type": "string"}}, "required": ["r"]}}`.

**Tool calling.** *Prompt-based*: the tools are described in the prompt and the model answers with JSON, `{"tool": "route_to", "arguments": {"room": "pantry"}}`, which our code **parses** (no JSON, broken JSON, no `"tool"` key), **validates** (unknown tool, missing or unknown arguments) and **executes** (exceptions). Every failure goes back **to the model as the tool result**, so it can correct itself. *Native*: the schemas go into the API request and the model returns structured calls (id, name, arguments); the result returns as a `tool` message with the matching `tool_call_id`.

**Tool selection.** A radar (correct 85%, costs 0.3) against a free housemate who points to the right room only 40% of the time (otherwise to the blue coin's room) is a two-armed [[Multi-Armed Bandit|bandit]]. With reward 1 for finding the red coin, minus the cost: radar $0.85 - 0.3 = 0.55$, housemate $0.40$. An ε-greedy learner (ε = 0.1, as in Lab 2) can learn this. The alternative writes the observed statistics into the tool descriptions.

> [!question] Q10 (a) Did tools help, compared with the memory agents and the oracle? Which tools, and where were steps lost? (b) What does native calling take off the developer's hands, and what not? (c) Which requests failed without documentation, and which part mattered most? (d) How fast does the bandit learner prefer the radar? One advantage and one risk of statistics in the tool description, against RL.

**(a)** From your run; the oracle is a scripted agent that sees the whole house. Expect a radar and a route call per coin; steps are lost only by invalid moves or takes, and replies without a tool call still use the 30-call budget.

**(b)** Native calling removes the format work: no JSON to extract, and format errors mostly disappear. It does not choose the right tool, guarantee valid argument values, plan the calls, decide when to stop, or validate and execute them; that is still our code.

**(c)** Expect failures where the name reveals nothing ("find out where your coin is" needs `cr`). The **name and description of what the tool does** matter most, then argument descriptions with valid values.

**(d)** This cell has no LLM, so its output is fixed: the share of runs using the radar is 0.59 over the first 10 rounds, 0.77 at round 50 and 0.88 over the last 50, below the ceiling of 0.95 (greedy 90% plus half the random 10%). A run whose first housemate try pays 1 stays with it (it never pays below 0) until exploration corrects it. Statistics in the description work at once ([[In-Context Learning|in-context]]), but the model may misweigh them, they go stale, and whoever writes the description controls them; a reward-measuring learner cannot be talked into a bad tool.

### The Model Context Protocol

Without a standard, $M$ agents and $N$ tools need $M \times N$ adapters. In **MCP** (Anthropic, 2024), a **server** offers tools (plus resources and prompts), and a **client** inside the agent application (the **host**) discovers and calls them, so $M + N$ implementations suffice (Lecture 8 counts the same with the letters swapped). Messages are **JSON-RPC 2.0**: a request has an `id`, a `method` and `params`, the response the same `id` and a `result` or `error`. A session starts with `initialize` (agree on version and capabilities); the tool methods are `tools/list` and `tools/call`; the usual transport is **stdio** (the client starts the server as a child process and they exchange JSON lines) or HTTP.

```json
{"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "route_to", "arguments": {"room": "bedroom"}}}
{"jsonrpc": "2.0", "id": 2, "result": {"content": [{"type": "text", "text": "go north; go west; go south"}], "isError": false}}
```

The lab's server uses the SDK's `FastMCP`, which generates the schemas from decorated functions.

> [!question] Q11 (a) What does FastMCP's schema of `route_to` lose about the argument compared with `function_to_schema`'s, where does it go, and why does it matter? (b) Did the MCP agent and the local agent play the same episode (look at what server and notebook each compute, and at the tool-call ids)? (c) $M \times N$ against $M + N$ for this lab; one thing MCP does not standardise that decides whether a tool is used well.

**(a)** FastMCP (mcp 1.8) gives the argument only `{"title": "Room", "type": "string"}`; its description and valid values end up inside the whole docstring, which becomes the tool's description. If your documentation experiment showed the model relies on those descriptions, it must now find valid values in prose, and a host showing only a description's first line drops them (Lab 4's does).

**(b)** No, although the house is the same: different schemas and fresh tool-call ids make every request new, so the cache cannot replay answers; at temperature 1.0 each is a new sample, and one different answer makes the episodes diverge.

**(c)** We wrote one server and client glue once; any other MCP host (a coding assistant) reuses the server unchanged, and ours can use any server. MCP does not standardise the quality of names and descriptions, how the host shows tools to the model, which tool to choose, or whether a tool is honest.

## Wrap-up (Q12)

> [!question] Q12 (a) Complete, with one number per part: "prompting techniques helped with ..., memory helped with ..., and tools helped with ...". (b) For each part, give one design decision that mattered more than the choice of LLM.

**(a)** If your run shows it: prompting for state tracking (detours, direct against CoT), memory for partial observability (`notes` against `none`), tools for locating and routing (tools against `notes`). **(b)** Checking moves against doors; keeping the system prompt; documenting tools.

## What to be able to answer

- Why CoT helps, its price, how it fails; the techniques and their calls; when self-consistency fails.
- What each memory strategy keeps; why `truncate` loses the instructions; notes against summaries.
- Working, episodic, semantic and procedural memory; bag-of-words cosine and its trap; stale memories.
- Tool schemas, native calling, MCP messages, $M + N$.

## Exam questions

> [!exam]- Open question: An LLM agent explores a partially observable house for 16 steps. Its prompt is built in one of three ways: trim (system prompt plus the last 4 steps), truncate (the newest messages that fit in 600 tokens, the system prompt included), notes (system prompt plus structured notes of doors and coins kept by code). (a) Which strategy loses the system prompt, from when, and with what effect on the agent's behaviour? (3 points) (b) Why is trim safer than truncate, although it keeps less of the history? (2 points) (c) Give two reasons why giving the agent the full history does not always help a small model. (3 points) (d) When would you prefer an LLM-written summary over notes kept by code? (2 points)
> **Key points:** truncate drops the oldest messages, so once the conversation exceeds 600 tokens the system prompt goes first; the agent loses rules, format and layout (invalid answers, possibly blue coins, invalid moves); trim always keeps the instructions and cuts only old steps, truncate cuts by age; facts buried in a long transcript, own wrong reasoning repeated, cost and latency, context window (in longer episodes); summary when no parser can be written.
>
> **(a)** `truncate`. It keeps the newest messages that fit in 600 tokens, and the system prompt is the oldest message. With a system prompt of about 200 tokens and about 70 tokens per step, the total passes 600 after five or six steps, and from then on the system prompt is dropped. The agent then no longer knows which coin is its own, the answer format, the valid commands or the layout: answers without an action (invalid commands), possibly blue coins, invalid moves.
>
> **(b)** `trim` cuts by importance: the system prompt is always kept, and only old steps are dropped. `truncate` cuts by position, so the most important message goes first.
>
> **(c)** Any two: relevant facts are scattered through a long transcript and a small model misses them (context rot); its own earlier wrong thoughts are in the context and get repeated; the prompt grows every step, raising cost and latency; in long episodes the prompt exceeds the context window and is cut.
>
> **(d)** When no parser can be written: open-ended observations such as free text or dialogue, where it is not known in advance which facts matter. Notes need a fixed schema; a summary is flexible but can drop or invent facts.

> [!exam]- Open question: An agent's long-term memory holds text records. At the start of a day it retrieves the k = 2 records most similar to the query "Oak Street red coins", using bag-of-words cosine similarity (lower-cased, punctuation removed, word counts, all words count). (a) Compute the cosine similarity of the query with R1 "Oak Street coins: red coins were seen in the kitchen", R2 "Elm Street lesson: red coins appear in the pantry" and R3 "Oak Street doors: from the kitchen: west to hallway". (4 points) (b) R2 is about another house. Explain why it outranks R3. (3 points) (c) The house is renovated and red coins now appear elsewhere. Give one change to the memory that limits the damage, and its trade-off. (3 points)
> **Key points:** query norm 2; R1: dot 5, norm √12, cosine 0.72; R2: dot 3, norm 3, cosine 0.50; R3: dot 2, norm 3, cosine 0.33; shared words count equally whatever they mean, the house name is one word, cosine removes length; date facts and prefer recent ones (or let observations override memories), at the cost of forgetting long-run patterns.
>
> **(a)** Query: oak, street, red, coins once each, so $\lVert \mathbf q \rVert = 2$.
> R1: coins twice, eight other words once, so $\lVert \mathbf r_1 \rVert = \sqrt{12} \approx 3.46$; $\mathbf q \cdot \mathbf r_1 = 1 + 1 + 1 + 2 = 5$; cosine $5 / (2 \cdot 3.46) \approx 0.72$.
> R2: nine words once, norm 3; shared street, red, coins: cosine $3/6 = 0.50$.
> R3: nine words once, norm 3; shared oak, street: cosine $2/6 \approx 0.33$.
>
> **(b)** Bag of words treats every word the same. R2 shares "red" and "coins" with the query; the house name, the only word that separates the houses, is one word of four, and "Street" is shared. R3 is about the right house but shares only the house name, so with k = 2 the right house's door record is dropped and the other house's lesson is retrieved. A metadata filter (one namespace per house) prevents this.
>
> **(c)** For example: store the day of each fact and count coin sightings only over recent days, or tell the model that observations override memories. Trade-off: a short window forgets the long-run pattern, and one observation is weak evidence for random facts like coin locations.

> [!exam]- Open question: An LLM agent uses tools in a text house. (a) What does an OpenAI-style tool schema contain, and why is the docstring "the whole interface" for the LLM? (2 points) (b) In prompt-based tool calling the agent parses, validates and executes a JSON request. Name what can fail at each step, and what the agent does with a failure. (3 points) (c) What does native tool calling take off the developer's hands, and what does it not solve? (3 points) (d) Write the JSON-RPC request an MCP client sends to call route_to with room "bedroom", and the shape of the response. (2 points)
> **Key points:** name, description, JSON Schema of the arguments; the model never sees the code; parse (no JSON, broken JSON, no tool key), validate (unknown tool, missing or unknown arguments), execute (exception); the error goes back to the model as the tool result; native: format and parsing; not solved: choice of tool, argument values, strategy, validation and execution; tools/call with name and arguments, result with content and isError, same id.
>
> **(a)** The tool's name, a description of what it does, and a JSON Schema of its arguments (type, description and valid values, which are required). The LLM never sees the code, so it decides from this text alone.
>
> **(b)** Parse: no JSON object, broken JSON, or no `"tool"` key. Validate: unknown tool, missing or unknown argument. Execute: the function raises an exception. The agent does not crash: it returns the error to the model as the tool result, so the model can correct the call.
>
> **(c)** Native calling handles the format: tools go in the API request and the answer comes back as structured calls, so no JSON has to be extracted and format errors mostly disappear. It does not choose the right tool, guarantee valid argument values, plan the calls or decide when to stop; validation and execution remain the developer's code.
>
> **(d)** `{"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "route_to", "arguments": {"room": "bedroom"}}}`, answered by `{"jsonrpc": "2.0", "id": 2, "result": {"content": [{"type": "text", "text": "<the route>"}], "isError": false}}`, with the same id (in the notebook's demo house the route is "go north; go west; go south").

> [!exam]- Open question: An LLM writes a complete plan for a route through a house with missing doors, which is then executed without feedback. (a) Explain why "let's think step by step" can improve the plan of a model that generates one token at a time. (3 points) (b) Name its price, and one typical way a chain-of-thought answer still fails. (2 points) (c) Self-consistency samples three chain-of-thought answers and takes the most frequent plan. When does this help, and when does it not? (3 points) (d) Why can comparing a 3B Llama model, a 4B Gemma model and a 12B Gemma model not show that chain-of-thought is an emergent ability? (2 points)
> **Key points:** each token is one forward pass with fixed computation; written intermediate states become input, turning a long problem into short lookups, with more computation in total; several times the tokens and time; a wrong intermediate statement is trusted later; helps with random errors and fails with systematic ones; size is confounded with family, data, training and quantisation, and there are too few models and tasks.
>
> **(a)** Each token comes from one forward pass with a fixed amount of computation. A direct plan must output moves that depend on where the agent is after each earlier move, and those positions are written nowhere. With chain-of-thought each intermediate state is written down and becomes input the model can attend to, so each step is a short lookup, and the model uses more computation in total.
>
> **(b)** Several times the tokens and time per answer. Failures: one wrong statement about a door or position is trusted by every later step; or the final plan contradicts the reasoning.
>
> **(c)** It helps when errors are random, so the correct plan is the most frequent. It does not help when errors are systematic (every sample takes the same tempting route through a missing door): the vote confirms the error. It also costs three calls.
>
> **(d)** The models differ in family, training data, recipe, instruction tuning and quantisation, so size is confounded with all of these, and three models with 12 tasks are far too few. Emergence is shown with many sizes within one family.

> [!exam]- Multiple choice: Which short-term memory strategy can lose the system prompt during an episode? (a) trim, the system prompt and the last 4 steps (b) truncate, the newest messages that fit in 600 tokens (c) summary, the system prompt, a summary and the last step (d) notes, the system prompt, code-kept notes and the current observation
> **Answer: (b).** It cuts by age, and the system prompt is the oldest message. The other three always put the system prompt first.

> [!exam]- Multiple choice (select all that apply): Which of these does native tool calling take care of, compared with prompt-based tool calling? (a) extracting the tool call from free text (b) choosing the right tool (c) returning the call in a structured format with name and arguments (d) checking that argument values are valid for the task
> **Answer: (a) and (c).** Choosing the tool and checking argument values stay with the model and the developer's validation code.

> [!exam]- Multiple choice: An agent keeps a map of which doors exist between the rooms of a house, built from its observations. In the four-type classification of agent memory, what kind is it? (a) working (b) episodic (c) semantic (d) procedural
> **Answer: (c).** It is general factual knowledge about the house. Episodic would be a record of the actions taken and their outcomes, procedural know-how for acting, working the context of the current step.

> [!exam]- Multiple choice: In MCP, what does a client send to learn which tools a server offers? (a) `initialize` (b) `tools/list` (c) `tools/call` (d) `notifications/tools/list_changed`
> **Answer: (b).** `tools/list` returns each tool's name, description and input schema. `initialize` agrees on version and capabilities, `tools/call` runs a tool, and the notification only says the list changed.

## Flashcards

> [!card]- What is open-loop planning for an LLM agent?
> The model writes the whole plan at once, and it is executed without any feedback.

> [!card]- Why does open-loop planning isolate the model's reasoning?
> Nothing in the environment can correct a mistake, so every error is the model's.

> [!card]- Why does writing intermediate steps help a model that generates one token at a time?
> Written states become input it can attend to, so each step is a short lookup.

> [!card]- What is the price of zero-shot chain-of-thought compared with a direct prompt?
> Several times the tokens per answer, and correspondingly more time.

> [!card]- How does a chain-of-thought plan typically fail?
> One wrong statement about a door or position, which later steps trust.

> [!card]- What does self-consistency do?
> Samples several chain-of-thought answers and takes the most frequent.

> [!card]- How many LLM calls does self-consistency with K samples cost?
> K calls.

> [!card]- When does self-consistency not help?
> When errors are systematic: every sample makes the same mistake, and the vote confirms it.

> [!card]- What does self-refine do?
> In Lab 3's version, a second call checks and corrects the first answer.

> [!card]- Why can comparing llama3.2 3B, gemma4 4B and gemma4 12B not show that CoT is emergent?
> Size is confounded with family, data, training and quantisation; emergence needs many sizes within one family.

> [!card]- Why is memory "engineered" for an LLM agent?
> The model only sees the messages sent with each call; we choose what goes in.

> [!card]- Short-term against long-term memory of an agent?
> Short-term: kept within the episode. Long-term: kept across episodes in an external store.

> [!card]- Why does truncating to the newest tokens lose the system prompt first?
> It cuts by age, and the system prompt is the oldest message.

> [!card]- Why is trim safer than truncate?
> Trim always keeps the system prompt and drops only old steps.

> [!card]- Why are notes kept by code more accurate than an LLM summary?
> A parser writes only observed facts; the LLM can drop or invent facts.

> [!card]- When is an LLM-written summary preferable to code-kept notes?
> When observations are open-ended and no parser or fixed schema exists.

> [!card]- Semantic against episodic memory, with a Coin House example of each?
> Semantic: facts (the door map). Episodic: a record of what the agent did on a day and the outcome.

> [!card]- Where do Lab 3 and Reflexion store a lesson the LLM writes from an episode?
> In episodic memory, as a reflection on what happened.

> [!card]- Under which memory type does Lecture 8's four-type list put stored debugging lessons?
> Procedural memory: know-how for acting.

> [!card]- What is consolidation in an agent's long-term memory?
> Facts about one thing are merged into one record that is updated, instead of a new record each time.

> [!card]- How does bag-of-words cosine rank memory records?
> Word-count vectors; cosine of the angle between record and query.

> [!card]- Why did another house's lesson rank first for the Oak Street query?
> It repeats the query's words; the house name is only one word of the query.

> [!card]- Why did the old long-term memory hurt after the renovation?
> It sent the agent through removed doors and to rooms that now hold blue coins.

> [!card]- What does a LangGraph checkpointer save?
> The graph state after every node, per thread (thread_id).

> [!card]- In LangGraph, what is a store for?
> Long-term records in namespaces, shared across threads.

> [!card]- Why is a tool's docstring "the whole interface" for an LLM?
> The model never sees the code, only the name, description and argument schema.

> [!card]- What does an OpenAI-style tool schema contain?
> Name, description, and a JSON Schema of the arguments.

> [!card]- What does a prompt-based agent do when a tool call fails to parse or validate?
> Returns the error to the model as the tool result, so it can correct itself.

> [!card]- What does native tool calling not solve?
> Choosing the right tool, valid argument values, and the strategy.

> [!card]- With native tool calling, how is a tool result linked to its call?
> A message with role "tool" carries the tool_call_id of the call.

> [!card]- What does FastMCP's generated schema lose compared with a parsed docstring?
> The argument descriptions; they end up in the free-text tool description.

> [!card]- What problem does MCP solve, in numbers?
> M agents and N tools need M × N adapters without it, M + N with it.

> [!card]- Which JSON-RPC methods does MCP use for tools?
> tools/list to discover, tools/call to call.

> [!card]- What is MCP's stdio transport?
> The client starts the server as a child process; they exchange JSON lines over standard input and output.

> [!card]- Name something MCP does not standardise that decides whether a tool is used well.
> The quality of tool names and descriptions (also: which tool to choose, whether a tool is honest).

> [!card]- True or false: in a 600-token truncate strategy, the system prompt is always kept.
> **False.** Truncate drops the oldest messages, and the system prompt is the oldest.

> [!card]- True or false: native tool calling removes the need to validate tool arguments.
> **False.** The model can still send invalid values; the developer's code must validate them.

> [!card]- True or false: with bag-of-words retrieval, a record about another house can outrank a record about the right house.
> **True.** Shared words count equally; the house name is one word among many.

> [!card]- Multiple selection: which strategies always keep the system prompt? (A) trim (B) truncate (C) summary (D) notes
> **A, C and D.** Truncate keeps only the newest messages that fit in 600 tokens.

> [!card]- Multiple selection: which are MCP JSON-RPC methods? (A) tools/list (B) tools/call (C) tools/run (D) initialize
> **A, B and D.** There is no tools/run; calling a tool is tools/call.

## Links

- **Course:** [[AGAI - Overview|Agentic AI overview]]
- **Lectures:** [[AGAI-L07b - Reasoning in LLMs]] (prompting techniques, CoT, self-consistency) · [[AGAI-L08 - Tools, Memory and Planning]] (memory types, tools, MCP)
- **Labs:** [[AGAI-Lab02 - Learning Agents]] (the Coin Game, bandits) · [[AGAI-Lab04 - Agent Loops and Multi-Agent Systems]] (ReAct closes the loop that Part I left open)
- **Concepts:** [[LLM Agent]] · [[Chain-of-Thought Prompting]] · [[In-Context Learning]] · [[Self-Consistency]] · [[Self-Refine]] · [[Tree of Thoughts]] · [[Test-Time Compute Scaling]] · [[Autoregressive Generation]] · [[Agent Memory]] · [[Partial Observability]] · [[Bag of Words]] · [[Tool Calling]] · [[Multi-Armed Bandit]] · [[Model Context Protocol (MCP)]]
- **Source:** `Lab3.ipynb`, Agentic AI 2026/2027 (UvA MSc AI), Lab 3, "LLM Agents: Reasoning, Memory and Tools", werkcollege 18 Nov 2026. Techniques: Kojima et al. (2022), Brown et al. (2020), Wei et al. (2022), L. Wang et al. (2023, plan-and-solve), X. Wang et al. (2023, self-consistency), Madaan et al. (2023).
