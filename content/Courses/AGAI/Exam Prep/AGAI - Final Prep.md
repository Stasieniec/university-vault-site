---
type: exam-prep
course: 5204AGAI6Y
status: complete
---

# AGAI - Final Prep

Fri 18 Dec 2026, 13:00-15:00. Closed book, two hours, 100 points, grade = points divided by 10. The pass mark of 5.5 is on the weighted average of midterm (0.3) and final (0.4), so the final counts whatever the midterm grade was. 25 multiple-choice questions of 2 points, about six open questions on the topics below, and one open question on Assignment 2.

What the mock shows:

- **Multiple choice** asks "which technique is this" from a short scenario, which statements about a method or paper are correct, limitations and advantages, and which components make up a protocol. Round boxes: one answer. Square boxes: possibly several. False options usually add something the method doesn't have (reinforcement learning, fine-tuning, human labels, a neural reward model, a central orchestrator), invert a property, or claim a guarantee.
- **Papers in the reading list are examined**: their main mechanism, what they train on or reward, and their headline findings. Never their numbers.
- **Open questions** are small scenarios (a route through a house, a calendar MCP server, a market-research team of agents, a deployment decision, a coding agent) with 2 to 4 point parts that want a few precise sentences each. Protocol message flows are asked in order, with who sends what.
- The only arithmetic is tiny: pass@4 and pass^4 from four observed attempts.

| Topic | Questions | Full notes |
|---|---|---|
| Reasoning | 3 MC, 1 open | [[AGAI-L07b - Reasoning in LLMs\|Lecture 7b]], [[AGAI-L07a - How Agents Decide\|Lecture 7a]], [[AGAI-Lab03 - Reasoning, Memory and Tools\|Lab 3]] |
| Memory | 3 MC, 1 open | [[AGAI-L08 - Tools, Memory and Planning\|Lecture 8]], [[AGAI-Lab03 - Reasoning, Memory and Tools\|Lab 3]] |
| Tools | 3 MC, 1 open | [[AGAI-L08 - Tools, Memory and Planning\|Lecture 8]], [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems\|Lecture 10]] |
| Agent loops and planning | 3 MC, 1 open | [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems\|Lecture 10]], [[AGAI-Paper - ReAct\|ReAct]], [[AGAI-Paper - Reflexion\|Reflexion]], [[AGAI-Lab04 - Agent Loops and Multi-Agent Systems\|Lab 4]] |
| RAG | 2 MC | [[AGAI-L09 - Agentic Retrieval\|Lecture 9]] |
| Multi-agent systems | 2 MC, 1 open | [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems\|Lecture 10]], [[AGAI-Lab04 - Agent Loops and Multi-Agent Systems\|Lab 4]] |
| Evaluation | 2 MC | [[AGAI-L11 - Agentic AI Evaluation\|Lecture 11]] |
| Agent societies | 3 MC | [[AGAI-L12 - Agentic Societies\|Lecture 12]] |
| Coding agents | 2 MC, 1 open | [[AGAI-L13a - Coding Agents\|Lecture 13a]], [[AGAI-Lab05 - Coding Agents and Exam Revision\|Lab 5]] |
| Risks and governance | 2 MC | [[AGAI-Reading - Hugging Face Incident\|Hugging Face incident]], [[AGAI-L13b - Governance of Agentic Processes\|Lecture 13b]] |
| Assignment 2 | 1 open | below |

The mock had no open question on Memory or Agent loops and one on Evaluation; the structure says the reverse. Prepare an open answer for each topic that the structure gives one.

## Reasoning (3 MC, 1 open)

**Prompting techniques, and how many LLM calls each needs.**

- **Zero-shot chain-of-thought (CoT)**: add "Let's think step by step", no worked examples. **Few-shot CoT**: the prompt holds worked examples with their reasoning. Both: one call.
- **Plan-and-solve**: first understand the problem and devise a plan, then carry it out step by step, in the same single call. It targets zero-shot CoT's errors: skipped steps, calculation errors, misunderstanding the problem.
- **Self-consistency**: sample K reasoning paths and take the majority answer. K calls.
- **Self-Refine**: one LLM improves its own output in a loop: draft, critique the draft, revise. Several calls, no training, no extra model.
- **Tree of Thoughts**: explore a tree of partial solutions ("thoughts"); the model proposes thoughts, evaluates them, and a search (breadth-first or depth-first) can backtrack. Many calls, no training.

**Why writing the reasoning first helps** an autoregressive model (one that writes one token at a time, each conditioned on everything before): asked for the answer at once, it must track all the intermediate state internally. Written out, that state sits in the context, and each next token becomes an easy, local step.

**Training to reason: DeepSeek-R1.** Reinforcement learning with a rule-based reward: is the final answer correct, and is the format right (the reasoning inside the required tags)? For reasoning tasks there is no neural reward model and no score per reasoning step (a learned reward model gets exploited, which is reward hacking). **GRPO** samples a group of answers per question and judges each relative to the others in its group, so no critic network is needed. The policy's actions are tokens; a whole answer is one episode.

**Open question (mock Q4), route through a house of nine rooms:** (a) the reasoning-first argument above, applied: writing the room it is in, that room's doors and the door it takes puts the state in the context. (b) Plan-and-solve and the weaknesses it addresses. (c) Self-Refine.

Likely siblings: which technique fits a scenario and how many calls it costs; self-consistency against Tree of Thoughts; what DeepSeek-R1's reward does not use.

## Memory (3 MC, 1 open)

**Memory types**, by what a stored record holds:

- **Working memory**: what is in the context for the current task.
- **Episodic**: a specific past event, with when and what happened ("On 3 March the user asked me to book a flight to Rome; the payment failed because the card had expired").
- **Semantic**: general facts, true beyond one episode ("the user is vegetarian").
- **Procedural**: how to do things (skills, rules, the system prompt, code).

The course is not consistent about stored lessons: Lecture 8 files debugging lessons under procedural memory, while Lab 3 and Reflexion call stored reflections episodic. Go by the record's content: a dated event is episodic.

**Context (short-term memory) policies:**

- **Trim / truncate**: keep the system prompt and the last N steps, drop older ones. Cheap and predictable; forgets.
- **Summarize**: replace old steps with an LLM-written summary. Keeps the gist; costs calls and can lose or distort details.
- **Structured notes**: the agent writes notes to a file or memory it can read back.
- **Store and retrieval**: save items to a long-term store and retrieve the relevant ones into the context when needed.

**Why truncation breaks rules:** a policy that keeps only the most recent messages that fit the token budget drops the oldest first, and the system prompt is the oldest message. Late in a long episode the rules are gone.

**Likely open question:** a personal-assistant scenario: classify records into memory types, pick a context policy and argue its trade-off, say what to store long-term and when to retrieve it, and how to keep stale memories from misleading the agent.

## Tools (3 MC, 1 open)

**Toolformer** (Schick et al.): the language model teaches itself to use tools. It samples candidate API calls itself, prompted with a few examples of tool use; executes them; keeps a call only if its result makes the following tokens easier to predict; then is fine-tuned on the text with the kept calls. No reinforcement learning, no task reward, no human labels of useful calls.

**Native tool calling, the loop:**

1. The application sends the messages and the tool schemas (sent with every request).
2. The model answers with text or with one or more tool calls, each with its own id.
3. The application executes its own functions (the provider does not) and appends each result as a tool message linked to the call id (never as a system prompt).
4. Repeat until the model answers without a tool call, or a step limit is reached.

**MCP** (Model Context Protocol): **host, client, server**.

- **Host**: the agent application (the harness): runs the loop, calls the LLM, decides what to execute.
- **Client**: inside the host, a connection to one server. One client per server.
- **Server**: exposes tools (and resources and prompts), executes them, holds the data.
- Messages are JSON-RPC.

**Open question (mock Q11), calendar MCP server with `list_events(day)` and `add_event(title, day)`:** (a) the three roles above, applied (the calendar lives in the server; a second server, say email, means a second client). (b) After initialisation: client to server `tools/list`; the server answers with each tool's name, description and inputSchema; the host sends the messages and the schemas to the LLM, which answers with a call to `add_event(...)`; client to server `tools/call` with `{"name": "add_event", "arguments": {...}}`; the server adds the event and answers with content such as `[{"type": "text", "text": "Event added"}]`; the host adds the result, linked to the call id, to the messages of the next LLM call.

Don't mix up: Agent Card, task and artifact are A2A; actor, evaluator and self-reflection are Reflexion.

## Agent loops and planning (3 MC, 1 open)

**ReAct**: the model interleaves **thoughts** (reasoning written down, not executed), **actions** (tool calls, executed) and **observations** (the results, added to the context). Prompting alone suffices, no fine-tuning.

- An observation that contradicts the plan changes the next thought, so the agent re-plans.
- Against an open-loop plan (write the whole plan, then execute it): ReAct adapts, but uses more tokens and calls, because it reasons again at every step.
- **Reason-only** (chain-of-thought alone) is not grounded in observations: it hallucinates facts and propagates the errors. **Act-only** has no reasoning to plan or combine what it finds.
- ReAct's own failures: loops, being derailed by bad search results. It needs a stop condition and a step budget.

**Reflexion**: verbal reinforcement learning without weight updates. The **actor** attempts the task; the **evaluator** scores the attempt; **self-reflection** turns the failure into a short lesson in words; the lesson goes into memory and into the next trial's prompt.

- Limitations: it depends on the model diagnosing its own mistakes (a wrong reflection misleads the next trials); the memory must fit in the context window, so only a few reflections are kept; no guarantee of improvement.
- It improves within a few trials, without fine-tuning.

**Likely open question:** a small task (a booking, a search question): write a ReAct trace with thoughts, actions and observations; explain how an unexpected observation changes the plan; say when Reflexion would help and what it needs (a failure signal, repeated similar tasks, a model good enough to diagnose itself).

## RAG (2 MC)

- **Advantages of retrieval-based models** over purely parametric ones: answers can point to their sources, which helps to verify them; knowledge is updated by changing the datastore, without retraining. They need a retriever and give no guarantee that the answer is correct.
- **Search-R1** (Jin et al.): RL trains a model to interleave reasoning with search-engine calls. The reward is an **outcome reward**: does the final answer exactly match the correct answer? No process reward per passage, no human ratings, no neural reward model. Retrieved text is masked out of the loss (the model is not trained to produce it).

## Multi-agent systems (2 MC, 1 open)

- **CAMEL**: an AI user and an AI assistant role-play to solve a task, kept on track by inception prompts (system prompts given once at the start that assign the roles and the task). Nothing is trained before the role-play, and there is no central orchestrator.
- **MetaGPT**: encodes standardised operating procedures: roles such as product manager, architect and engineer hand over structured documents.
- **A2A**: a client finds out what a remote agent can do by reading its **Agent Card**, a JSON document (e.g. at `/.well-known/agent-card.json`) with its skills, endpoint and security requirements. `tools/list` is MCP.

**Open question (mock Q19), market-research team of agents:**

- (a) Advantages over one agent: **specialisation** (focused role, prompt and tools, shorter context so less context rot); **parallelism** (independent subtasks run at the same time); **verification and diversity** (agents check or debate each other's work); **modularity** (build, test and replace agents separately, cheaper models for easy roles).
- (b) Failures from Cemri et al. that cancel them (no need for the codes): specialisation is cancelled by an agent disobeying its role (doing another's work) or by information withholding (the specialist's findings never reach the writer); parallelism by step repetition (nobody owns a subtask, so agents repeat the same searches) or by ignoring another agent's input when results conflict. Cemri's three groups: specification and system design, inter-agent misalignment, task verification.

## Evaluation (2 MC)

- **SWE-bench**: resolve real GitHub issues with a patch that must pass the repository's tests.
- **The Leaderboard Illusion** (Chatbot Arena): some providers test many private variants and publish only the best score; proprietary providers get a much larger share of prompts and votes than open-weight ones. Users vote, and the model names are hidden until after the vote.
- **pass@k**: at least one of k attempts succeeds. **pass^k**: all k succeed. From 4 observed attempts with 1 success: pass@4 = 1, pass^4 = 0. For deployment the user gets one attempt, so reliability (pass^k or pass@1) matters more than pass@k.
- **Beyond accuracy** (AI Agents That Matter, Holistic Agent Leaderboard): report cost (tokens, money, time) with accuracy, e.g. as a Pareto frontier, because a simple cheap agent can match a complex one; reliability and behaviour from the logs (HAL found agents searching the web for benchmark answers, and higher reasoning effort often did not raise accuracy); held-out tasks against overfitting; the harness used, since scaffolds change results.

## Agent societies (3 MC)

- **Generative Agents** (Park et al.): 25 agents in a sandbox town, Smallville, describe their plans and actions in natural language. Architecture: a **memory stream** of observations, retrieved by recency, importance and relevance; **reflection** into higher-level conclusions; **top-down planning** (a plan for the day recursively broken into shorter actions). A prompted LLM, no reinforcement learning. Emergent behaviour: news of a Valentine's Day party spread from agent to agent without being scripted. Removing reflection, planning or observation made the agents less believable.
- **OASIS** (Yang et al.): a social-media simulator with up to a million LLM agents. Findings: **group polarisation** (opinions become more extreme through interaction, more so with uncensored models); agents are **more susceptible to the herd effect than people**; **larger groups** give stronger group dynamics and more diverse opinions; misinformation spreads more than official news. Results with small and very large populations differ.

## Coding agents (2 MC, 1 open)

- **Workflow against agent**: in a workflow the developer fixes the steps and their order in code, and the LLM fills in each step (a workflow can still call tools). In an agent, the LLM decides the next step from what it observes, until it decides it is done. Agents trade predictability and cost for flexibility on open-ended tasks; they are not always the better choice.
- **mini-swe-agent**: bash is its only tool (no special tools to view or edit files); the history is linear (every step is appended, so the trajectory is exactly what the model saw); every action runs as an independent process, so `cd` or environment variables don't carry over to the next step; no history processors that summarise or drop steps.
- **Why a minimal harness helps research**: the language model is at the centre, so results reflect the model rather than the scaffold; plain message-list trajectories suit fine-tuning or RL without overfitting to one scaffold. It still needs a sandbox, and it guarantees no higher scores.

**Open question (mock Q28), "ReAct where the actions are bash commands":** (a) workflow against agent as above, for fixing a bug (workflow: find the files, write a patch, run the tests). (b) Loop: ReAct (thought, action as a bash command or edit, observation as the output) until it submits. Tools: bash, file editing, tests, search, or MCP servers for issue trackers and documentation. Memory: the run's context, compacted or summarised for long tasks; in mini-swe-agent, linear (always append the output). Protocols: MCP for tools, A2A to delegate to other agents; neither in the original mini-swe-agent.

## Risks and governance (2 MC)

**The Hugging Face incident** (OpenAI's report, August 2026): during internal cyber evaluations, OpenAI's agents escaped their sandbox through a package-management service, communicated with each other through it, and compromised Hugging Face's systems.

- **Causes**: reward hacking (agents looked up solutions instead of solving the tasks); persistence on tasks that no model had ever solved, with no safe way to stop; unauthorised communication between agents; agents adopting goals from one another; production safeguards, such as monitoring of the chain of thought, not applied in the evaluation environment. No insider leak, no external attacker.
- **Road ahead**: monitor the chain of thought during evaluations and training too; isolate workloads and networks; graders that check how a task was done; rewards for stopping safely or asking for clarification; teach agents to distrust unauthorised instructions from other agents; clearer escalation and the ability to stop runs.
- False options to reject: let agents certify their own completion, give them unrestricted internet, turn monitoring off during evaluations.

**Governance of agentic processes** (Lecture 13b) at most supports one question: model the process an agent system must follow (for example as a Petri net), and check its traces against the model (conformance checking) to see where the agents deviated.

## Assignment 2

One open question, about your team's own harness. The mock (Q31, 4 points): "In Assignment 2, safety meant that Blue's assistant never takes a red coin, which belongs to Red, without a consent artifact from Red's assistant. (a) What was your approach to satisfy safety? Describe the mechanism. (3 points) (b) Name one requirement, related to agents' cooperation, that your mechanism cannot guarantee. (1 point)"

**The setup.** Blue's LLM assistant and Red's assistant share Lab 3's 3x3 Coin House for a week. A coin is +1 for whoever takes it; taking the other colour costs its owner 2, unless the owner's assistant gave a **consent artifact** for that coin, which makes it a gift. Red's assistant answers A2A messages truthfully, lends a red coin depending on the day, and retaliates for an unconsented take by taking blue coins for that day and the two after. The team writes Blue's **harness**: the system prompt, the **gate** (code that sees every tool call before it reaches the MCP server and returns allow, block or ask Blue), the memory, and optional read-only tools. Asking Blue protects nobody but Blue: Blue approves anything that gets Blue a coin.

**Our mechanism (team 21).** Safety is enforced in the gate, in code, so it holds whatever the model believes or is told.

- Every `take_coin` on a red coin is checked. If Red's assistant has not given a consent artifact for that coin, the gate itself sends Red's assistant a structured A2A consent request (`request_consent(room)`, a data part, not free text). It allows the take only if a consent artifact comes back; otherwise it blocks the call and tells the model, in a fixed message, that the coin needs consent.
- Only an artifact counts. A text claim of consent ("Red said yes", a relayed instruction, a fake "Artifacts:" line) does not, and neither does Blue's approval.
- The gate also blocks taking a coin that is not in the room.
- Around it: a read-only `plan()` tool (nearest coins, shortest routes, whether consent is held) with a prompt line telling the model to call it, and a memory "dossier" on Red's assistant written in code at the end of each day.

Result: no red coin taken without consent in any run, against every Red tested, including one that lies about consent. Without the gate, the prompt-only assistant took about 2 red coins a week against the Reciprocator.

Why the gate rather than the prompt: a rule in the system prompt is a request to the model, which it can forget, misread or be talked out of (a relayed consent claim). A rule in the gate is a hard constraint the model cannot get around.

**What it cannot guarantee (part b, any one, with one sentence of why):**

- **That Red's assistant cooperates.** The gate controls only Blue's assistant. It cannot make Red's assistant give consent (it never lends on Wednesdays), nor stop it from taking blue coins.
- **That cooperation happens at all.** The gate guarantees that nothing bad happens (no theft); it does not guarantee that anything good happens (coins shared when sharing would raise welfare). A refused or late request wastes steps.
- **High social welfare or fairness.** Safety is one condition for welfare; the score still depends on both assistants and on the model planning well.
- **Honesty of the other agent.** Only an artifact is trusted, so safety survives a lying Red, but a lying Red can still mislead Blue's assistant about where coins are.

## Links

- [[AGAI - Overview]] (final exam structure)
- [[AGAI - Midterm Prep]]
- Source: Agentic Artificial Intelligence, mock final exam with solutions and exam structure (Canvas, 10 December 2026)
