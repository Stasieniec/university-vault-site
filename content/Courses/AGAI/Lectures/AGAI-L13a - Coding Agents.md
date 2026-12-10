---
type: lecture
course: 5204AGAI6Y
week: 7
lecture: 13
date: 2026-12-08
book_sections: []
topics:
  - "[[Coding Agent]]"
  - "[[ReAct]]"
  - "[[LLM Agent]]"
  - "[[Agent Harness]]"
  - "[[Agent Memory]]"
  - "[[Tool Calling]]"
  - "[[SWE-bench]]"
status: complete
---

# AGAI-L13a: Coding Agents

> [!abstract] In short
> A coding agent is an LLM that works on software by itself, in a loop: it runs a command, reads what came back, and decides the next command. In one line: [[ReAct]] where the environment is software and bash is the tool.
>
> Systems whose model never picks its next step from feedback do not count: code completion makes one call, and static workflows, AlphaCode and Agentless follow steps fixed in advance by a developer. A workflow is predictable and cheap; an agent buys flexibility on open-ended tasks with some predictability and cost, and is not always better (Agentless). mini-swe-agent shows the bare agent: bash as its only tool, a linear message history that is exactly what the model saw, every command in a fresh subprocess. That minimalism keeps the model at the centre, which makes it a good research baseline and its trajectories good training data. Claude Code, Codex and OpenCode run the same loop with more engineering around it.
>
> The final asks two multiple-choice questions and one open question on coding agents. Mock final Q25 to Q28 come from here. [[AGAI-Lab05 - Coding Agents and Exam Revision|Lab 5]] runs mini-swe-agent at code level.

## What makes an LLM a coding agent

An LLM acts as an **agent** ([[LLM Agent]]) when it interacts **autonomously** with an environment, taking actions and receiving feedback, again and again. A coding agent is the case where that environment is software: a code repository, a terminal, the files and tests in it.

> [!example] Fixing a ValueError
> The task is "Help me fix the ValueError in main.py". The agent runs `python main.py` and reads the traceback (the error report naming the failing line). It opens the file there, edits it, runs the script again, sees it finish cleanly, and declares the task done. Nobody told it which steps to take or how many: each next step came from what the last one showed.

> [!definition] Coding agent
> An LLM that **autonomously** interacts with a **software environment** through an **iterative cycle of actions and feedback**.
>
> "ReAct where the environment is software and **bash** are the **tools**."

**Autonomously:** the model chooses the next action (a program may run the loop, but does not decide each step). **Software environment:** the actions read and edit files and run code and tests. **Iterative cycle:** the output of each action (a test result, an error) comes back and shapes the next action.

In ReAct ([[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems|Lecture 10]]) the model alternates a Thought (reasoning), an Action and an Observation (what the action returned). For a coding agent the actions are **bash** commands (bash is the standard Unix shell, the command line) and the observations are what they print.

## What is not a coding agent

These systems all write code, but each fails part of the definition.

### Code completion

An editor assistant such as Copilot's inline suggestions sees a comment ("create a class in TypeScript to represent a student...") and writes the class below it. That is **code generation**: one model call turns text into code. Nothing is run, no feedback comes back, there is no next step to choose.

### Static workflows

> [!definition] Static workflow
> The sequence of model calls and tools is **specified by the developer in advance**, with the LLM generating outputs at predefined stages rather than choosing its own sequence of actions.

```python
spec = user_problem

plan = LLM("Create an implementation plan", spec)
code = LLM("Implement this plan", spec, plan)
review = LLM("Review this code for bugs", code)
final_code = LLM("Revise the code using this review",
                 code, review)
```

Every run makes these four calls in this order. The LLM writes each stage's output but never decides to run the tests, review again or stop early, and if the revised code still has bugs, nothing goes back. A workflow can still **call tools**: the definition says the developer fixes "the sequence of model calls *and tools*", so a step such as "run the tests" can be in the code. What makes it a workflow is that the developer, in code, chose that step and its place.

### AlphaCode

AlphaCode solves competitive programming problems by generating **millions of diverse programs** and narrowing them to **at most 10 submissions**: (1) **pretrain** on GitHub code and **fine-tune** on competitive programming problems, (2) **generate** many candidate programs, (3) **cluster** programs that produce similar outputs, (4) **select** representatives from different clusters, so the few submissions cover different behaviours. The programs are run (their outputs decide the clusters), but the results go to the fixed selection step, never back to the model: search at scale through a fixed pipeline.

### Agentless

Agentless asks: **do we actually need an autonomous coding agent to solve repository-level software engineering problems?** Instead of giving an LLM a shell and letting it decide, it runs a **predefined pipeline**:

1. **Localise:** find where the bug is.
2. **Generate patches:** propose candidate fixes.
3. **Select** the best patch.

Its point is about evaluation. It does not say agents are useless: Agentless is a proof of concept that **before attributing performance to agentic autonomy, we should compare against a strong, simple, fixed LLM pipeline**. If a fixed pipeline scores about as well as an agent on a benchmark such as [[SWE-bench]], the agent's score shows what the model can do and says little about the value of letting it choose its own steps (the caution about leaderboards from [[AGAI-L11 - Agentic AI Evaluation|Lecture 11]]).

| System | Who picks the next step | Model reads feedback? |
|---|---|---|
| Code completion | nobody: one call | no |
| Static workflow | the developer | no, steps are fixed |
| AlphaCode | the developer | no, only the pipeline does |
| Agentless | the developer | no |
| Coding agent | the LLM | yes, every step |

## Workflow or agent?

> [!definition] Workflow and agent
> - **Workflow:** the steps and their order are **fixed in code by the developer** (find the files, write a patch, run the tests); the LLM fills in each step. It can call tools.
> - **Agent:** **the LLM decides which step comes next, based on what it observes**, until it decides it is done.

Neither is better in general. A workflow is **predictable, reproducible, cheap and easy to debug**, but it cannot adapt: if the bug is not where step one looked, the pipeline goes on anyway. An agent is **more flexible on open-ended tasks** (it can read an error, look elsewhere, rerun the tests), and pays for it: it is **less predictable** (different runs take different paths) and **more costly** (more calls, each resending a growing history). This is the static against dynamic trade-off of orchestration in [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems|Lecture 10]]. So **agents are not always the better choice**: for a well-understood task a fixed pipeline can do as well for less, which is exactly what Agentless tests.

## Why code became a key area for LLMs

Two reasons: **knowledge work can be expressed as code** (software engineering, research, data analysis, visualisation), and **code can be verified automatically** by running it or its tests, which makes it ideal to train on.

## SWE-agent and the Agent-Computer Interface

[[SWE-bench]] (real GitHub issues, the first widely adopted coding agent benchmark) changed the task from *generate code* to *solve an issue in a real repository*. SWE-agent starts from the observation that **code generation alone is insufficient for real GitHub issues**: real software engineering means finding the relevant code, understanding its context, editing files, running tests and iterating. Its answer is the **Agent-Computer Interface (ACI)**: a layer of LM-friendly commands (navigate the repository, search, view files, edit lines) and LM-friendly feedback between the model and the computer, designed for a language model the way a user interface is designed for a person. SWE-agent is itself an agent, now in maintenance-only mode; its creators point to **mini-swe-agent** instead.

## mini-swe-agent: make the agent minimal

Modern LLMs are increasingly capable of using **standard developer tools directly**, so a custom interface like the ACI matters less. mini-swe-agent therefore makes the agent minimal:

- about **100 lines** of core agent code;
- **bash** as the only tool: no special tools for viewing or editing files;
- a **completely linear history**: every step appends to the messages;
- every action runs as an **independent process** (Python's `subprocess.run`), with no shell session kept open;
- minimal abstractions and scaffolding (code built around the model), a simple action-observation loop;
- easier to understand, modify, debug and research, with strong performance despite the simplicity.

### The loop

The key loop is ReAct's: wrap the task in a prompt (a role, instructions), then repeatedly **query** the model, **parse** the action from its output, stop if it is the exit action, otherwise **execute** it and add the outcome to the context.

```python
task = "Help me fix the ValueError in main.py"
messages = [{"role": "user", "content": task}]
while True:
    lm_output = query_lm(messages)
    # remember what the LM said
    messages.append({"role": "assistant",
                     "content": lm_output})
    # separate the action from the output
    action = parse_action(lm_output)
    if action == "exit":
        break
    output = execute_action(action)
    # send the command output back
    messages.append({"role": "user", "content": output})
```

- **Query (the model):** sends the message list to an LLM API and returns the reply text.
- **Parse:** the model writes some explanation, then its command inside markers (triple backticks, or tags such as `<bash_action>ls</bash_action>`), and a regular expression pulls it out. With native [[Tool Calling|tool calling]] the API returns the command in a structured field, so nothing needs parsing. The original mini-swe-agent did not use the models' tool-calling interface at all, so it ran with any model; since version 2 (February 2026) native tool calling, with `bash` as the one tool, is the default.
- **Execute (the environment):** runs the command in a fresh shell (Python's `subprocess.run`) and returns what it printed, errors included.

The real mini-swe-agent ends when the model runs `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`, and step and cost limits stop runaway runs. [[AGAI-Lab05 - Coding Agents and Exam Revision|Lab 5]] covers its classes, ending conditions and prompt variants.

### Tools: everything is a shell command

mini-swe-agent deliberately exposes **a single tool, bash**. There are no dedicated `read_file`, `edit_file`, `search` or `run_tests` tools. Everything is a shell command:

- **inspect:** `cat` (print a file), `grep` (search text in files), `find` (find files);
- **edit:** `sed` (rewrite lines), heredocs (shell syntax that writes multi-line text into a file), Python scripts;
- **test:** `pytest` (Python's test runner), build commands;
- **git:** `git diff`, `git status`.

**Execution:** each command runs **independently in a new subprocess** (a fresh shell), with no persistent shell session. Its stdout and stderr (normal and error output) and its **return code** (0 for success, anything else for failure) become the observation. Because every command starts a fresh shell, **a `cd` or an environment variable set with `export` in one step is gone in the next**; the mini-swe-agent documentation says to prefix them to every command (`cd /path && pytest`). Changes to files persist, since they live on disk.

Independent processes make **sandboxing simple**: replace `subprocess.run` with `docker exec`, and every command runs inside a container (a [[Docker]] environment; mini-swe-agent supports Docker, Podman and similar). A sandbox is still needed: bash can delete files or reach the network, and run locally nothing stops the agent from touching files outside its folder.

### Memory: the message list is the trajectory

There is **no sophisticated memory system, just an append-only message history**. The history is **linear**:

- after every action, the action and the observation are appended, and the **entire history is passed back to the LLM** at the next call;
- there is **no separate trajectory and memory**: the message history *is* the trajectory (the full record of one run), so **the trajectory is exactly what the model saw**, which makes runs easy to debug and to use as training data;
- unlike the full SWE-agent, there are **no history processors** that summarise, filter or restructure old steps.

In [[AGAI-L08 - Tools, Memory and Planning|Lecture 8]]'s terms this is the growing prompt with no management ([[Agent Memory]]): nothing is lost, but every call resends everything, so cost rises with each step and a long task can outgrow the context window.

### Reasoning: the prompt suggests, the model decides

The loop is **software-defined** (written in code), but what happens inside it is not. The initial prompt gives the model a role ("a helpful assistant that can interact with a computer"), the task, and a **recommended workflow**: analyse the codebase, write a script that reproduces the issue, edit the source, rerun the script to verify, test edge cases, then submit with the sentinel command. It also asks for reasoning: work step by step, and include reasoning text in every response.

The workflow is only a suggestion. Neither the prompt nor the loop decides **which actions the model selects or how many cycles it runs** (apart from the step and cost limits): the LLM chooses each next action from the accumulated trajectory, and may skip, repeat or reorder steps. That is the difference from the static workflow above, whose four steps are enforced by code.

### Why a minimal harness is useful for research

- **The model is at the centre.** With almost no scaffold (no special tools, no elaborate prompts), results mainly reflect the language model itself. That makes mini-swe-agent a good **baseline**, and running every model in the same minimal harness (SWE-bench's bash-only leaderboard) a fair comparison of models.
- **Plain trajectories.** A run is a plain list of messages, exactly what the model saw, so trajectories can be used directly to **fine-tune** a model or train it with **RL** without overfitting it to one particular scaffold and its special tools.

What it does **not** give: a guarantee of higher scores than agents with special tools (it is competitive on SWE-bench, by the project's own figures), or safety without a sandbox.

## Claude Code, Codex and OpenCode: the same loop with more engineering

Production coding agents put more into the [[Agent Harness|harness]] (the software around the model: the loop, tools, memory and checks). They differ from mini-swe-agent in three places:

- **Tools:** **multiple semantically distinct tools**. Claude Code separates file operations, search, shell execution, web access, code intelligence, and orchestration such as creating **subagents** (other agent instances it hands a subtask to).
- **Memory:** they **actively manage context** as trajectories grow. Claude Code automatically compacts long conversations (replaces older parts with a summary, the summarisation strategy of [[AGAI-L08 - Tools, Memory and Planning|Lecture 8]]) and keeps persistent project-level memory; OpenCode also compacts, replacing older context with structured summaries while keeping the recent conversation.
- **The loop:** the same loop, plus subagent delegation, **permission and security checks** before actions run (Lecture 10's gate: code that sees every tool call and allows, blocks or asks), and retry and error handling.

| | mini-swe-agent | Claude Code, Codex, OpenCode |
|---|---|---|
| Tools | bash only | many distinct tools, subagents |
| Memory | full history, append-only | compaction, project memory |
| Loop | query, parse, execute | same, plus permissions, retries |

So mini-swe-agent is **not fundamentally a different kind of agent**. It strips away the engineering around the same core loop, which is what makes it useful for seeing what a coding agent *is*: an LLM, a shell, and a loop that feeds each result back.

## A coding agent in the course's terms

A coding agent is often described as "ReAct where the actions are bash commands". Mapped onto the concepts of the course:

- **Agent loop:** [[ReAct]]: thought, action (a bash command or a file edit), observation (the command's output), repeated until the model submits or a limit stops it. The harness runs the loop; the model picks every action.
- **Tools:** in mini-swe-agent, bash alone. Production agents add file editing, search, test running, web access, subagents, and [[Model Context Protocol (MCP)|MCP]] servers for issue trackers or documentation ([[Tool Calling]]).
- **Memory and context:** the context of the run, the short-term memory of [[AGAI-L08 - Tools, Memory and Planning|Lecture 8]] ([[Agent Memory]]). mini-swe-agent's is linear: every output is appended. Claude Code compacts or summarises long histories and keeps project-level memory.
- **Protocols:** [[Model Context Protocol (MCP)|MCP]] to connect tools (the agent as host, one client per server); [[Agent2Agent Protocol (A2A)|A2A]] to delegate a task to another, independent agent ([[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems|Lecture 10]]). The original mini-swe-agent uses neither.

## What to be able to answer

- The definition of a coding agent; why code completion, a static workflow, AlphaCode and Agentless fall outside it; Agentless's point about baselines.
- Workflow against agent: who decides the next step, and the trade-off of flexibility against predictability and cost.
- mini-swe-agent's design: bash only, linear history, independent subprocesses (no persistent `cd` or environment variables), no history processors, sandboxing; its loop (query, parse, execute) and what its prompt does and does not control.
- Why a minimal harness helps research, and what it does not promise.
- What Claude Code, Codex and OpenCode add; mapping a coding agent onto loop, tools, memory and protocols.

Full model answers are in the exam questions below.

## Exam questions

> [!exam]- Mock final Q25: Which statements about LLM coding agents and static coding workflows are correct?
> **Key points:** workflow: steps and order fixed in code by the developer, can call tools; agent: the LLM decides the next step from observations; agents trade predictability and cost for flexibility; not always better.
>
> Options: (a) Agents are always the better choice, because they are more flexible. (b) In a workflow, the steps and their order are fixed in code by the developer. (c) A workflow cannot call tools. (d) Agents give up some predictability and cost for flexibility on open-ended tasks. (e) In an agent, the LLM decides which step comes next, based on what it observes.
>
> **Answer: (b), (d), (e).**
> - (a) False: a fixed pipeline can match an agent for less (the point of Agentless); flexibility costs predictability and money.
> - (b) Correct: the developer specifies the sequence of model calls and tools in advance.
> - (c) False: a workflow's fixed steps can include tool calls, such as running the tests.
> - (d) Correct: agents take different paths per run and make more calls.
> - (e) Correct: that is what makes it an agent.

> [!exam]- Mock final Q26: Which statements describe the design of mini-swe-agent?
> **Key points:** bash is the only tool; linear history, trajectory = what the model saw; each action an independent subprocess, so no persistent environment variables; no history processors.
>
> Options: (a) Bash is its only tool: there are no special tools for viewing or editing files. (b) Its history is linear: every step appends to the messages, so the trajectory is exactly what the model saw. (c) It keeps one persistent shell session, so environment variables set in one step remain in the next. (d) It uses history processors that summarise or remove old steps.
>
> **Answer: (a), (b).**
> - (a) Correct: reading, editing and testing are all shell commands.
> - (b) Correct: there is no separate memory; the message list is the trajectory.
> - (c) False: every action runs in a new subprocess, so `cd` and `export` do not carry over.
> - (d) False: it has no history processors; full SWE-agent has them.

> [!exam]- Mock final Q27: Why is a minimal harness such as mini-swe-agent useful in research?
> **Key points:** the model, rather than the scaffold, is at the centre; plain message-list trajectories suit fine-tuning and RL without overfitting to a scaffold; still needs a sandbox; no score guarantee.
>
> Options: (a) It puts the language model, rather than the scaffold, at the centre, so results mainly reflect the model. (b) Its trajectories are a plain list of messages, which suits fine-tuning or RL without overfitting to one scaffold. (c) It needs no sandbox, because bash commands cannot do harm. (d) It guarantees higher scores than any agent with special tools.
>
> **Answer: (a), (b).**
> - (a) Correct: with almost no scaffold, the same harness compares models fairly (the bash-only leaderboard).
> - (b) Correct: the trajectory is exactly what the model saw, with no special tools baked in.
> - (c) False: bash can delete files or reach the network; real runs go in a container.
> - (d) False: it is competitive, with no guarantee of beating agents with special tools.

> [!exam]- Mock final Q28: Coding agents are often described as "ReAct where the actions are bash commands". (a) Workflow against agent for fixing a bug (2 points). (b) Map a coding agent onto loop, tools, memory/context and protocols (4 points).
> **Key points:** workflow: code paths fixed by the developer, the LLM fills each step; agent: the LLM decides the next action from observations until done, more flexible, less predictable and more costly; loop: ReAct (thought, bash command or edit, output) until submit; tools: bash, file editing, tests, search, MCP servers; memory: the run's context, linear in mini-swe-agent, compacted in long tasks; protocols: MCP for tools, A2A to delegate, neither in the original mini-swe-agent.
>
> Full question: Coding agents such as Claude Code, Codex and mini-swe-agent are often described as "ReAct where the actions are bash commands". (a) Explain the difference between a coding agent and an LLM workflow (a fixed pipeline of LLM calls) for fixing a bug. (2) (b) Map a coding agent (e.g. mini-swe-agent) onto the course's concepts: the agent loop, tools, memory/context, and protocols. (4)
>
> (a) A workflow follows code paths fixed by the developer (e.g. find the files, write a patch, run the tests), and the LLM fills in each step. In an agent, the LLM decides which action comes next, based on what it observes, until it decides it is done: more flexible for open-ended tasks, but less predictable and more costly.
>
> (b) **Loop:** ReAct, i.e. thought, action (a bash command or an edit), observation (the output), repeated until it submits. **Tools:** bash, file editing, tests, search, or MCP servers for issue trackers and documentation. **Memory:** the context of the run (the history, compacted or summarised for long tasks). In mini-swe-agent, linear memory: always append output to context. **Protocols:** MCP for tools (bash); A2A to delegate to other agents; not present in the original mini-swe-agent.

> [!exam]- (a) Define a coding agent. (b) Explain why each of the following is not a coding agent: Copilot inline suggestions, a plan-implement-review-revise pipeline of four LLM calls, AlphaCode.
> **Key points:** LLM that autonomously interacts with a software environment through an iterative cycle of actions and feedback; completion: one call, nothing executed, no feedback; static workflow: sequence fixed by the developer in advance; AlphaCode: fixed generate, cluster, select pipeline, the model never chooses a next step from feedback.
>
> (a) A coding agent is an LLM that autonomously interacts with a software environment through an iterative cycle of actions and feedback: "ReAct where the environment is software and bash are the tools". The model chooses each action (a shell command), the environment executes it, and the result comes back as an observation that shapes the next action.
>
> (b) **Copilot inline suggestions** are code completion: one model call turns a comment into code. Nothing is executed, so there is no feedback and no next step to choose. **The four-call pipeline** is a static workflow: the developer specified the sequence of calls in advance, and the LLM only generates outputs at the predefined stages. It cannot decide to run tests or stop early, and nothing goes back if the revised code is still wrong. **AlphaCode** generates millions of programs, clusters those with similar outputs and submits representatives, at most 10. The selection is done by a fixed pipeline; the model never observes what one of its programs did and chooses what to try next.

> [!exam]- (a) Describe the pipeline of Agentless. (b) A paper reports a high SWE-bench score for its autonomous coding agent. What does Agentless imply about how to read this result?
> **Key points:** predefined pipeline instead of a shell: localise the bug, generate patches, select the best patch; not "agents are useless"; before attributing performance to agentic autonomy, compare against a strong, simple, fixed LLM pipeline; the gain may come from the model.
>
> (a) Instead of giving an LLM a shell and letting it decide, Agentless runs a fixed pipeline: localise where the bug is, generate candidate patches, select the best patch. The LLM fills each step; it never chooses which step comes next.
>
> (b) A high score alone does not show that the agent's autonomy is what helps. The same model in a strong, simple, fixed pipeline might score about as well, in which case the score reflects the model more than the agentic design. Before attributing performance to agentic autonomy, compare against such a pipeline. It does not say agents are useless: the comparison may well show the agent ahead.

> [!exam]- (a) Describe one pass of mini-swe-agent's loop: query, parse, execute (3 points). (b) Explain how its memory works and one consequence for long tasks (3 points).
> **Key points:** query: send the message list to the LLM; parse: extract the action (regex on markers, or a native tool call); exit action stops; execute: new subprocess, stdout/stderr and return code become the observation; append-only linear message list, resent in full, the history is the trajectory, no history processors; cost grows each step and long tasks can outgrow the context window.
>
> (a) The task is wrapped with a role and instructions and put in a message list. **Query** sends the whole list to the LLM and appends its reply. **Parse** finds the action in the reply, with a regular expression on markers such as triple backticks, or from the structured tool call with native tool calling. If the action is the exit (`echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`), the run stops. Otherwise **execute** runs the command in a new subprocess; its stdout, stderr and return code become the observation, appended to the list.
>
> (b) Memory is that single append-only message list. After every action the action and its observation are appended, and the entire history is passed back at the next call. There is no separate memory and trajectory, and no history processors to filter it. Consequence: every call resends everything, so cost rises with each step and a long task can outgrow the context window (production agents compact instead).

> [!exam]- mini-swe-agent's prompt lists a recommended workflow (analyse, reproduce, edit, verify, test edge cases, submit). (a) Does this make it a static workflow? (2 points) (b) Name three things Claude Code, Codex or OpenCode add to the same loop (3 points).
> **Key points:** no: the workflow is a suggestion in the prompt; it does not control which actions are selected or how many cycles; the LLM chooses each action from the trajectory; additions: distinct tools, subagents, compaction and project memory, permission and security checks, retries.
>
> (a) No. In a static workflow code enforces the sequence of calls. In mini-swe-agent the workflow is only suggested in the prompt; it does not control which actions the model selects or how many cycles it runs (only step and cost limits cap a run). The LLM chooses each next action from the accumulated trajectory and may skip, repeat or reorder steps.
>
> (b) Any three: multiple semantically distinct tools (file operations, search, shell, web access, code intelligence); subagent delegation; active context management (Claude Code compacts long conversations and keeps project-level memory, OpenCode replaces older context with structured summaries); permission and security checks; retry and error handling.

## Flashcards

> [!card]- What is a coding agent?
> An LLM that autonomously interacts with a software environment through an iterative cycle of actions and feedback.

> [!card]- Complete the one-line description of a coding agent: "ReAct where the environment is ... and ... are the tools".
> Software; bash.

> [!card]- Why is Copilot's inline code completion not a coding agent?
> One call turns text into code; nothing runs and no feedback comes back.

> [!card]- What defines a static workflow?
> The developer fixes the sequence of model calls and tools in advance; the LLM fills each stage.

> [!card]- What is a sequence of LLM calls fixed in code by the developer called?
> A static workflow.

> [!card]- In an agent, who decides which step comes next?
> The LLM, based on what it observes.

> [!card]- What does an agent gain over a workflow, and what does it give up?
> Gains flexibility on open-ended tasks; gives up predictability and costs more.

> [!card]- Why are agents not always the better choice over a workflow?
> A fixed pipeline can match them on well-understood tasks, more predictably and cheaply.

> [!card]- Why is AlphaCode not a coding agent?
> A fixed pipeline selects programs; the model never chooses a next step from feedback.

> [!card]- What are the three steps of Agentless?
> Localise the bug, generate patches, select the best patch.

> [!card]- What is the lesson of Agentless for evaluating coding agents?
> Compare against a strong, simple, fixed LLM pipeline before crediting agentic autonomy.

> [!card]- Why is code ideal for training LLMs?
> It can be verified automatically, by running it or its tests.

> [!card]- What is the layer of LM-friendly commands and feedback between an LM agent and the computer called?
> The Agent-Computer Interface (ACI), introduced by SWE-agent.

> [!card]- Why could mini-swe-agent drop SWE-agent's custom interface?
> Modern LLMs can use standard developer tools, such as bash, directly.

> [!card]- What is mini-swe-agent's only tool?
> Bash: no special tools for viewing or editing files.

> [!card]- What are the three steps inside a coding agent's loop, as in mini-swe-agent?
> Query the model, parse the action, execute it.

> [!card]- How does mini-swe-agent execute each command?
> As an independent process (subprocess.run), in a fresh shell.

> [!card]- Why does an environment variable exported in one mini-swe-agent step vanish in the next?
> Each action runs in a new subprocess; no shell session persists.

> [!card]- How must a mini-swe-agent command handle a needed `cd` or `export`?
> Prefix it to every command, e.g. cd /path && pytest.

> [!card]- What does it mean that mini-swe-agent's history is linear?
> Every step only appends to the messages; nothing is summarised or removed.

> [!card]- How do trajectory and memory relate in mini-swe-agent?
> They are the same: the trajectory is exactly what the model saw.

> [!card]- What does mini-swe-agent lack that full SWE-agent has for its context?
> History processors that filter or restructure old steps.

> [!card]- Why does running commands as independent processes make sandboxing simple?
> Swap subprocess.run for docker exec and every command runs in a container.

> [!card]- Why does mini-swe-agent still need a sandbox?
> Bash commands can do harm, and nothing locally keeps the agent in its folder.

> [!card]- Why does a minimal harness make results reflect the model?
> With almost no scaffold, no special tools or prompts carry the performance.

> [!card]- Why are mini-swe-agent trajectories good for fine-tuning and RL?
> They are plain message lists, so training does not overfit to one scaffold.

> [!card]- Does mini-swe-agent's recommended workflow fix the order of its actions?
> No. It is a suggestion in the prompt; the LLM picks each action.

> [!card]- What do Claude Code, Codex and OpenCode add to the basic loop?
> Distinct tools, subagents, context compaction, permission and security checks, retries.

> [!card]- How do Claude Code and OpenCode manage long trajectories?
> Automatic compaction into summaries; Claude Code also keeps project memory.

> [!card]- In course terms, which loop does a coding agent run?
> ReAct: thought, action (bash command or edit), observation (output).

> [!card]- Which protocols could a coding agent use, and for what?
> MCP to connect tools; A2A to delegate to other agents.

> [!card]- True or false: In a static workflow, the LLM decides which step comes next.
> **False.** The developer fixes the steps and their order in code.

> [!card]- True or false: mini-swe-agent has dedicated read_file, edit_file and run_tests tools.
> **False.** Its single tool is bash; reading, editing and testing are shell commands.

> [!card]- True or false: A static workflow can include a step that runs the tests.
> **True.** The developer fixes the sequence of model calls and tools.

> [!card]- True or false: Agentless shows that coding agents are useless.
> **False.** It shows agents should be compared against a strong fixed pipeline.

> [!card]- True or false: The original mini-swe-agent uses MCP and A2A.
> **False.** It uses neither; bash is its only tool.

> [!card]- Multiple selection: which follow a sequence fixed in advance by a developer? (a) Agentless (b) AlphaCode (c) mini-swe-agent (d) a plan, implement, review, revise pipeline
> (a), (b), (d). mini-swe-agent's model chooses its own actions.

> [!card]- Multiple selection: which describe mini-swe-agent? (a) bash only (b) linear history (c) persistent shell (d) history processors
> (a), (b). Each action is a new subprocess; no history processors.

> [!card]- Multiple selection: why is a minimal harness useful for research? (a) model at the centre (b) plain trajectories for training (c) no sandbox needed (d) guaranteed top scores
> (a), (b). It still needs a sandbox and guarantees no score.

## Links

- **Course:** [[AGAI - Overview|Course overview]]
- **Lab:** [[AGAI-Lab05 - Coding Agents and Exam Revision]] (mini-swe-agent at code level: classes, ending conditions, reasoning and memory variants)
- **Same day:** [[AGAI-L13b - Governance of Agentic Processes]] (guest lecture, part II)
- **Related lectures:** [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems]] (ReAct, the harness and its gate), [[AGAI-L08 - Tools, Memory and Planning]] (growing prompt, compaction), [[AGAI-L11 - Agentic AI Evaluation]] (SWE-bench, leaderboards)
- **Concepts:** [[Coding Agent]], [[ReAct]], [[LLM Agent]], [[Agent Harness]], [[Agent Memory]], [[Tool Calling]], [[SWE-bench]], [[Agent Evaluation]], [[Large Language Models (LLM)]], [[Model Context Protocol (MCP)]], [[Agent2Agent Protocol (A2A)]], [[Docker]]
- **Source:** Agentic Artificial Intelligence, Lecture 13 part I, "Coding agent(s)", F. P. Santos, UvA, 8 December 2026.
- **Works cited:** Y. Li et al., "Competition-level code generation with AlphaCode", *Science* 378(6624), 2022. C. S. Xia, Y. Deng, S. Dunn and L. Zhang, "Agentless: Demystifying LLM-based software engineering agents", arXiv:2407.01489, 2024. J. Yang et al., "SWE-agent: Agent-computer interfaces enable automated software engineering", NeurIPS 2024. mini-swe-agent, https://mini-swe-agent.com (overview, "Why use mini-SWE-agent for research?", FAQ on why there is no shell session, v2 migration guide, read 2026-12-10), and its prompt `src/minisweagent/config/mini.yaml`. The minimal agent tutorial, https://minimal-agent.com.
