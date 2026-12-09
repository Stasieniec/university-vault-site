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
> What is a coding agent, once the products around it are stripped away? It is an LLM that works on software by itself, in a loop: it runs a command, reads what came back, and decides the next command. In one line: [[ReAct]] where the environment is software and bash is the tool.
>
> Several well-known code systems do not count, because their model never picks its next step from feedback: code completion makes one call, and static workflows, AlphaCode and Agentless follow steps a developer fixed in advance. Agentless also carries a warning for evaluation: before crediting an agent's autonomy, compare it with a strong fixed pipeline. The second half dissects mini-swe-agent, about 100 lines of Python with bash as its only tool and a plain message list as its memory, and shows that Claude Code, Codex and OpenCode run the same loop with more engineering around it.
>
> It feeds the final exam (multiple choice and short open questions); there is no mock exam for it yet. [[AGAI-Lab05 - Coding Agents and Exam Revision|Lab 5]] runs mini-swe-agent at code level.

## What makes an LLM a coding agent

Start from the general idea of an [[LLM Agent|LLM agent]]. An LLM acts as an **agent** when it interacts **autonomously** with an environment, by taking actions and receiving feedback, again and again. A coding agent is the case where that environment is software: a code repository, a terminal, the files and tests in it.

> [!example] Fixing a ValueError (an illustration)
> The task is "Help me fix the ValueError in main.py". The agent runs `python main.py` and reads the traceback (the error report that names the failing line). It opens the file around that line, edits it, runs the script again, sees it finish cleanly, and declares the task done. Nobody told it to run the script first or how many times to try: each next step came from what the last one showed.

> [!definition] Coding agent
> An LLM that **autonomously** interacts with a **software environment** through an **iterative cycle of actions and feedback**.
>
> "ReAct where the environment is software and **bash** are the **tools**."

Each of the three phrases does work:

- **Autonomously** means the model chooses the next action. A program written around it may run the loop, but it does not decide what happens at each step.
- **Software environment** means the actions are things done to software: reading files, editing them, running code and tests.
- **Iterative cycle of actions and feedback** means the output of each action (a test result, an error message) comes back to the model and shapes the next action.

In ReAct ([[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems|Lecture 10]]) the model alternates a Thought (reasoning about what to do next), an Action and an Observation (what the action returned). For a coding agent the actions are **bash** commands (bash is the standard Unix shell, the command line for reading, editing and running files) and the observations are what they print.

## What is not a coding agent

The definition is easiest to see through systems that write code but fail one of its three parts.

### Code completion

An editor assistant such as Copilot's inline suggestions sees a comment ("create a class in TypeScript to represent a student that has a name, an id, and a list of courses...") and writes the class below it. That is **code generation**: one model call turns text into code. Nothing is run, no feedback comes back, and there is no next step to choose.

### Static workflows

> [!definition] Static workflow
> The sequence of model calls and tools is **specified by the developer in advance**, with the LLM generating outputs at predefined stages rather than choosing its own sequence of actions.

```python
spec = user_problem

plan = LLM("Create an implementation plan", spec)
code = LLM("Implement this plan", spec, plan)
review = LLM("Review this code for bugs", code)
final_code = LLM("Revise the code using this review", code, review)
```

Every run makes these four calls in this order. The LLM writes each stage's output, but never decides to run the tests, review again or stop early, and if the revised code still has bugs, nothing goes back. In the terms of Giovanni Sileno's guest lecture ([[AGAI-L06b - What Would Make a Chatbot an Agent|Lecture 6b]]), this is an agentic workflow, where the workflow governs the agent. An autonomous agent reverses that: the agent governs the workflow.

### AlphaCode

AlphaCode (DeepMind, Li et al., *Science* 2022) solves competitive programming problems at competition level. It generates **millions of diverse programs** with specially trained transformer networks, then filters and clusters them down to **at most 10 submissions**. The pipeline has four steps:

1. **Pretrain** a language model on GitHub source code, then **fine-tune** it on CodeContests, DeepMind's dataset of competitive programming problems and solutions.
2. **Generate** many candidate programs.
3. **Cluster**: programs that produce similar outputs are grouped into behavioural clusters.
4. **Select** representative programs from different clusters.

Clustering exists because many of the generated programs behave identically. Picking one program per cluster spreads the 10 submissions over genuinely different behaviours instead of spending them on copies of the same solution. (Outside the course material: the filtering step keeps only programs that pass the example tests given in the problem statement.)

The programs are run (their outputs decide the clusters), but the results go to the fixed selection step, never back to the model. So AlphaCode is search at scale through a fixed pipeline: the model never looks at what one of its programs did to decide what to try next.

### Agentless

Agentless (Xia, Deng, Dunn and Zhang, University of Illinois Urbana-Champaign, 2024) asks: **do we actually need an autonomous coding agent to solve repository-level software engineering problems?** Instead of giving an LLM a shell and letting it decide, it runs a **predefined pipeline**:

1. **Localise:** find where the bug is.
2. **Generate patches:** propose candidate fixes.
3. **Select** the best patch.

Its point is about evaluation. In the lecture's reading it does not say agents are useless: Agentless is a proof of concept that **before attributing performance to agentic autonomy, we should compare against a strong, simple, fixed LLM pipeline**. If a fixed pipeline scores about as well as an agent on a benchmark such as [[SWE-bench]], the agent's score shows what the model can do, and says little about the value of letting it choose its own steps. It fits [[AGAI-L11 - Agentic AI Evaluation|Lecture 11]]'s caution about reading too much into a leaderboard score.

| System | Who decides the next step | Does the model act and read feedback? |
|---|---|---|
| Code completion | nobody: one call | no |
| Static workflow | the developer | no: each stage reads the previous stage's output, nothing is run |
| AlphaCode | the developer | no: programs are run, but only the pipeline uses the results |
| Agentless | the developer | no: localise, patch, select |
| Coding agent | the LLM | yes, every step |

## Why code became a key area for LLMs

Since GPT-3 (2020), **code generation** has been a key investment area for LLMs, for two reasons:

- **Knowledge work can be expressed as code**: software engineering, but also research, data analysis and visualisation. A model that writes good code can do much more than programming.
- **Code can be verified automatically**, which makes it ideal to train on. Running a program or its tests says whether the output is right without a human grader, so correct and incorrect attempts can be told apart at scale.

### Before 2020: software is natural

Generating code is older than LLMs: in compilers (Aho, Lam, Sethi and Ullman's textbook *Compilers*), **code generation** is the phase that maps an intermediate representation of a program into the target language, such as machine code.

The idea closest to LLMs is **"On the Naturalness of Software"** (Hindle, Barr, Gabel, Su and Devanbu). Natural language allows immense freedom, yet people mostly use sentences far simpler than Shakespeare's. Is software the same? Their finding: **code is also very regular, even more so than natural language.** Regular text is predictable, and predictable text is what statistical language models learn well, so code suits them.

### A short history since 2020

- **2021:** Codex by OpenAI. (Outside the course material: this Codex was a code-generation model; the name came back in 2025 for an agent.)
- **2022:** AlphaCode; [[ReAct]].
- **2023:** [[SWE-bench]], the first widely adopted coding agent benchmark. The task changes from *generate code* to *solve an issue* in a real repository.
- **2024:** SWE-agent; OpenDevin (now OpenHands); Agentless.
- **2025:** Claude Code and OpenAI Codex, and models optimised for coding (for example GPT-5-Codex).
- **2025 to 2026:** [[Agent Harness|agent harnesses]] (the software around the model: the loop, tools, memory and checks), long-horizon agents (agents that keep working on one task over many steps), multi-agent orchestration (the Codex App).

## SWE-agent and the Agent-Computer Interface

SWE-agent (Yang et al., NeurIPS 2024) starts from the observation that **code generation alone is insufficient for real GitHub issues**. Real software engineering means finding the relevant code, understanding its context, editing files, running tests and iterating. So the question becomes: can an LLM interact with a computer, iteratively, like a software engineer?

Its answer introduced the **Agent-Computer Interface (ACI)**, a layer between the LM agent and the computer, designed for a language model the way a user interface is designed for a person (the SWE-agent paper's analogy):

```
              LM-friendly commands
LM agent  ──────────────────────────▶  Computer
          navigate repo, search files,   (terminal,
          view files, edit lines          filesystem)
          ◀──────────────────────────
           LM-friendly environment feedback
```

SWE-agent is itself an agent: the model picks each command, and the ACI shapes which commands exist and how feedback looks.

SWE-agent is now in maintenance-only mode. Its creators say it has been superseded by **mini-swe-agent**, which is simpler and more flexible while being as performant.

## mini-swe-agent: make the agent minimal

SWE-agent put its effort into a carefully designed ACI. But modern LLMs are increasingly capable of using **standard developer tools directly**, so a custom interface matters less. mini-swe-agent goes the other way and makes the agent minimal:

- about **100 lines** of core agent code;
- **bash** as the main computer interface;
- minimal abstractions and scaffolding;
- a simple action-observation loop;
- easier to understand, modify, debug and research;
- strong performance despite the simplicity.

It is the course's example because it is simple, fully open source, part of a recent trend, competitive on leaderboards and able to run different models. The alternatives are harder to take apart: the lecture calls Codex a black box and model-dependent (tied to its provider's models); Claude Code's source code has leaked, but it is complex and model-dependent; OpenCode and SWE-agent are complex.

### The loop

The key loop is ReAct's:

1. Start with a prompt instructing the model to create or fix some code.
2. Wrap the prompt (add a role, instructions).
3. **Query** the language model.
4. **Parse** the output to identify the action the model suggests.
5. If it is the exit action, stop; otherwise continue.
6. **Execute** the action, and add its outcome to the context.
7. Repeat.

In code (the minimal-agent.com tutorial behind mini-swe-agent):

```python
task = "Help me fix the ValueError in main.py"
messages = [{"role": "user", "content": task}]
while True:
    lm_output = query_lm(messages)
    # remember what the LM said
    messages.append({"role": "assistant", "content": lm_output})
    # separate the action from the output
    action = parse_action(lm_output)
    if action == "exit":
        break
    output = execute_action(action)
    # send the command output back
    messages.append({"role": "user", "content": output})
```

Each of the three calls is one part of the agent:

- **Query (the model).** `query_lm` sends the message list to an LLM API and returns the reply text. With a library such as LiteLLM (one interface to over 100 providers) the model is a single string, so different models are easy to test.
- **Parse.** The model writes some explanation, then its command inside markers, for example `<bash_action>cd /path/to/project && ls</bash_action>` (XML-style) or a block between triple backticks. Triple backticks work for most models; some smaller or open-source models do better with one format or the other. A regular expression pulls the command out. With native [[Tool Calling|tool calling]] the API returns the command in a structured field, so nothing needs parsing. Native tool calling has been mini-swe-agent's default since **v2 (February 2026)**.
- **Execute (the environment).** `execute_action` runs the command with Python's `subprocess` module, in a shell, with a timeout (30 seconds in the tutorial), and returns what it printed, errors included.

The real mini-swe-agent ends a run differently from the tutorial's `"exit"`: the model submits by running `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`, and step and cost limits stop runaway runs. [[AGAI-Lab05 - Coding Agents and Exam Revision|Lab 5]] goes through its classes, ending conditions and prompt variants.

### Tools: everything is a shell command

mini-swe-agent deliberately exposes **a single tool, bash**. There are no dedicated `read_file`, `edit_file`, `search` or `run_tests` tools. Everything becomes a shell command:

- **inspect:** `cat` (print a file), `sed` (print or rewrite lines), `grep` (search text in files), `find` (find files);
- **edit:** `sed`, heredocs (a shell construct that writes multi-line text into a file), Python scripts;
- **test:** `pytest` (Python's test runner), build commands;
- **git:** `git diff`, `git status`.

**Execution:** the environment runs **each command independently in a new subprocess** (a fresh shell). Its stdout and stderr (normal output and error output) and its **return code** (0 for success, anything else for failure) become the observation sent back to the model. (From mini-swe-agent's own prompt, beyond the part shown in the lecture:) Because every command starts a fresh shell, a `cd` or a variable set in one command is gone by the next, which is why commands that need a directory chain it themselves (`cd /path && ls`). Changes to files persist, since they live on disk.

### Memory: the message list is the trajectory

There is **no sophisticated memory system, just an append-only message history**:

- the agent keeps a single **messages list** with the interaction so far;
- after every action, the action and the environment's observation are appended, and on the next iteration the **entire history is passed back to the LLM** as context;
- there is **no separate trajectory and memory**: the message history *is* the trajectory (the full record of one run's reasoning, actions and observations);
- unlike the full SWE-agent, there are **no history processors** that filter or restructure the context.

In [[AGAI-L08 - Tools, Memory and Planning|Lecture 8]]'s terms this is the growing prompt with no management (see [[Agent Memory]]): it keeps every step, but every call resends everything, so cost rises with each step and a long task can outgrow the context window.

### Reasoning: the prompt suggests, the model decides

The loop is ReAct-like: the LLM reasons, takes a shell action, observes the result and reasons again. The loop itself is **software-defined** (written in code), but what happens inside it is not.

The initial prompt (`mini.yaml`) gives the model a role ("You are a helpful assistant that can interact with a computer"), the task ("Please solve this issue: {{task}}"), and a **recommended workflow**:

1. analyse the codebase by finding and reading relevant files;
2. create a script to reproduce the issue;
3. edit the source code to resolve the issue;
4. verify the fix by running the script again;
5. test edge cases;
6. submit with `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`, on its own, after which the agent cannot continue.

The prompt also explicitly encourages reasoning: "this workflow should be done step-by-step", and "Your response SHOULD include reasoning text explaining what you're doing".

The workflow is only a suggestion. Neither the prompt nor the loop decides **which actions the model selects or how many cycles it runs** (apart from the step and cost limits that cap a run): the LLM chooses each next action from the accumulated trajectory, and may skip, repeat or reorder steps. This is what separates mini-swe-agent from the static workflow above, whose four steps are enforced by code.

## Claude Code, Codex and OpenCode: the same loop with more engineering

Production coding agents differ from mini-swe-agent in three places:

- **Tools.** The harness exposes **multiple semantically distinct tools**. Claude Code separates file operations, search, shell execution, web access, code intelligence, and orchestration such as creating **subagents** (other agent instances it hands a subtask to).
- **Memory.** They **actively manage context** as trajectories grow long. Claude Code automatically compacts long conversations and supports persistent project-level memory; OpenCode uses automatic compaction, replacing older context with structured summaries while keeping the recent conversation. (Compaction is summarisation, one of the context strategies of [[AGAI-L08 - Tools, Memory and Planning|Lecture 8]].)
- **The loop.** The same basic loop, with additions: subagent delegation, **permission and security checks** before actions run ([[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems|Lecture 10]]'s gate: code that sees every tool call and decides to allow, block or ask), and retry and error handling.

| | mini-swe-agent | Claude Code, Codex, OpenCode |
|---|---|---|
| Tools | bash only | many distinct tools, subagents |
| Memory | full history, append-only | compaction, project memory |
| Loop | query, parse, execute | same, plus permissions, retries, delegation |

So mini-swe-agent is **not fundamentally a different kind of agent**. It strips away much of the engineering around the same core agentic loop, and that is what makes it useful for understanding what a coding agent *is*: an LLM, a shell, and a loop that feeds each result back.

## What to be able to answer

- The definition of a coding agent and its three parts; why code completion, a static workflow, AlphaCode and Agentless fall outside it.
- AlphaCode's four steps and why it clusters; Agentless's three steps and its point about baselines.
- Why code is a key area for LLMs; the naturalness of software.
- SWE-agent's motivation and the Agent-Computer Interface; why mini-swe-agent dropped it.
- mini-swe-agent's loop (query, parse, execute), its single tool, how commands are executed, its memory, and what the prompt does and does not control.
- What Claude Code, Codex and OpenCode add to the same loop.

Full model answers are in the exam questions below.

## Exam questions

> [!exam]- (a) Define a coding agent. (b) Explain why each of the following is not a coding agent: Copilot inline suggestions, a plan-implement-review-revise pipeline of four LLM calls, AlphaCode.
> **Key points:** LLM that autonomously interacts with a software environment through an iterative cycle of actions and feedback (ReAct with software as environment, bash as tools); completion: one call, nothing executed, no feedback; static workflow: sequence fixed by the developer in advance, LLM fills predefined stages; AlphaCode: fixed generate, cluster, select pipeline, the model never chooses a next step from feedback.
>
> (a) A coding agent is an LLM that autonomously interacts with a software environment through an iterative cycle of actions and feedback: "ReAct where the environment is software and bash are the tools". The model chooses each action (a shell command), the environment executes it, and the result comes back as an observation that shapes the next action.
>
> (b) **Copilot inline suggestions** are code completion: one model call turns a comment into code. Nothing is executed, so there is no feedback and no next step to choose. **The four-call pipeline** is a static workflow: the developer specified the sequence of calls in advance, and the LLM only generates outputs at the predefined stages. It always makes the same four calls in the same order, cannot decide to run tests or stop early, and nothing goes back if the revised code is still wrong. **AlphaCode** generates millions of programs, clusters those with similar outputs and selects representatives, at most 10 submissions. The selection is done by a fixed pipeline; the model never observes what one of its programs did and chooses what to try next.

> [!exam]- (a) Describe the pipeline of Agentless and how it differs from an autonomous coding agent. (b) A paper reports a high SWE-bench score for its autonomous coding agent. What does Agentless imply about how to read this result?
> **Key points:** predefined pipeline instead of a shell: localise the bug, generate patches, select the best patch; not "agents are useless"; before attributing performance to agentic autonomy, compare against a strong, simple, fixed LLM pipeline; the gain may come from the model.
>
> (a) Instead of giving an LLM a shell and letting it decide, Agentless runs a fixed pipeline: localise where the bug is, generate candidate patches, select the best patch. The LLM fills each step; it never chooses which step comes next.
>
> (b) A high score alone does not show that the agent's autonomy is what helps. The same model in a strong, simple, fixed pipeline might score about as well, in which case the score reflects the model's ability more than the agentic design. Agentless is a proof of concept that before attributing performance to agentic autonomy, one should compare against such a pipeline. The lecture's reading is that the message is not "agents are useless": the comparison may well show the agent ahead.

> [!exam]- (a) Give two reasons why code became a key investment area for LLMs. (b) What did "On the Naturalness of Software" find, and why does it matter for language models of code?
> **Key points:** knowledge work can be expressed as code (software engineering, research, data analysis, visualisation); code can be verified automatically, ideal to train; code is very regular, even more so than natural language; regular means predictable, which language models capture.
>
> (a) Much knowledge work can be expressed as code (software engineering, research, data analysis, visualisation), so a good code model does far more than programming. And code can be verified automatically, by running it or its tests, which gives a training signal without human graders: ideal to train on.
>
> (b) Natural language allows immense freedom, yet people use far simpler sentences than Shakespeare's. Hindle et al. asked whether software is the same and found that code is also very regular, even more so than natural language. Regular text is predictable, and statistical language models are built to learn predictable patterns, so code is a natural fit for them.

> [!exam]- (a) What problem did SWE-agent address, and what is its Agent-Computer Interface? (b) Why does mini-swe-agent manage without one?
> **Key points:** code generation alone is insufficient for real GitHub issues: find relevant code, understand context, edit, run tests, iterate; ACI: layer between LM agent and computer with LM-friendly commands (navigate, search, view, edit lines) and LM-friendly feedback; modern LLMs can use standard developer tools directly, so bash suffices; about 100 lines, as performant.
>
> (a) Solving a real GitHub issue needs more than generating code: the engineer finds the relevant code, understands its context, edits files, runs tests and iterates. SWE-agent asked whether an LLM can work with a computer like that, and introduced the Agent-Computer Interface: a layer between the LM agent and the computer (terminal and filesystem) offering LM-friendly commands (navigate the repository, search files, view files, edit lines) and LM-friendly environment feedback, designed for a model as a user interface is designed for a person.
>
> (b) Modern LLMs are increasingly capable of using standard developer tools directly, so a custom interface adds less. mini-swe-agent uses bash as its only interface, about 100 lines of core code and minimal scaffolding, and, by its creators' account, is as performant as SWE-agent, which is now in maintenance-only mode.

> [!exam]- Describe the loop of mini-swe-agent. For each of query, parse and execute, say what it does, and explain how mini-swe-agent's memory works.
> **Key points:** prompt wrapped with role and instructions; query: send the message list to the LLM; parse: extract the action from the output (regex on markers, unnecessary with native tool calling, the v2 default); exit action stops; execute: run the command in a new subprocess, stdout/stderr and return code become the observation; append-only message list, entire history resent, history is the trajectory, no history processors.
>
> The task prompt is wrapped with a role and instructions and put in a message list. Each iteration: **query** sends the whole list to the LLM and appends its reply; **parse** identifies the action in the reply, with a regular expression on markers such as triple backticks or `<bash_action>` tags in the text-based version, or from the structured tool call with native tool calling, the default since v2 (February 2026). If the action is the exit (in mini-swe-agent, `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`), the run stops. Otherwise **execute** runs the command independently in a new subprocess; its stdout, stderr and return code become the observation, appended to the list. Then repeat.
>
> Memory is that single append-only message list. After every action the action and its observation are appended, and the entire history is passed back to the LLM at the next call. There is no separate memory and trajectory: the history is the trajectory. Unlike SWE-agent, there are no history processors to filter or restructure it, so the context and the cost per call grow with every step.

> [!exam]- mini-swe-agent's prompt lists a six-step recommended workflow (analyse, reproduce, edit, verify, test edge cases, submit). (a) Does this make mini-swe-agent a static workflow? (b) Name three things Claude Code, Codex or OpenCode add to the same loop, and explain why mini-swe-agent is still useful to study.
> **Key points:** no: the workflow is a suggestion in the prompt; it does not control which actions are selected or how many cycles (only step and cost limits cap a run); the LLM chooses each action from the accumulated trajectory; additions: multiple semantically distinct tools, subagents, compaction and persistent memory, permission and security checks, retry and error handling; same core loop with the engineering stripped away, so it shows what a coding agent is.
>
> (a) No. In a static workflow code enforces the sequence of calls. In mini-swe-agent the workflow is only suggested in the prompt, which also encourages step-by-step reasoning; the prompt's workflow does not control which actions the model selects or how many cycles it runs (only the step and cost limits cap a run). The LLM chooses each next action from the accumulated trajectory and may skip, repeat or reorder steps.
>
> (b) Any three: multiple semantically distinct tools (file operations, search, shell, web access, code intelligence); orchestration and subagent delegation; active context management (Claude Code compacts long conversations and keeps project-level memory, OpenCode replaces older context with structured summaries); permission and security checks; retry and error handling. mini-swe-agent is not a different kind of agent: it is the same core loop with most of this engineering stripped away, which makes it easy to see what a coding agent is.

> [!exam]- Multiple choice (one answer). Which system lets the LLM choose its own next step from the feedback of earlier steps?
> **Key points:** only mini-swe-agent's loop leaves the next action to the model; Agentless, AlphaCode and the four-call pipeline are fixed in advance.
>
> (a) Agentless (b) AlphaCode (c) mini-swe-agent (d) a plan, implement, review, revise pipeline
>
> **Answer: (c).** Agentless (localise, generate patches, select) and AlphaCode (generate, cluster, select) are fixed pipelines, and the four-call pipeline is a static workflow.

## Flashcards

> [!card]- What is a coding agent?
> An LLM that autonomously interacts with a software environment through an iterative cycle of actions and feedback.

> [!card]- Complete the one-line description of a coding agent: "ReAct where the environment is ... and ... are the tools".
> Software; bash.

> [!card]- Why is Copilot's inline code completion not a coding agent?
> One call turns text into code; nothing runs and no feedback comes back.

> [!card]- What defines a static workflow?
> The developer fixes the sequence of model calls and tools in advance; the LLM fills predefined stages.

> [!card]- What is a sequence of LLM calls fixed in advance by the developer called?
> A static workflow.

> [!card]- How does AlphaCode solve a programming problem?
> Generates millions of programs, filters and clusters them, submits at most 10.

> [!card]- How does AlphaCode form its clusters?
> Programs producing similar outputs are grouped into behavioural clusters.

> [!card]- Why does AlphaCode select programs from different clusters?
> So the few submissions cover different behaviours instead of copies of one solution.

> [!card]- Why is AlphaCode not a coding agent?
> A fixed pipeline selects programs; the model never chooses a next step from feedback.

> [!card]- What are the three steps of Agentless?
> Localise the bug, generate patches, select the best patch.

> [!card]- What question does Agentless ask?
> Do we need an autonomous agent to solve repository-level software engineering problems?

> [!card]- What is the lesson of Agentless for evaluating coding agents?
> Compare against a strong, simple, fixed LLM pipeline before crediting agentic autonomy.

> [!card]- Why is code ideal for training LLMs?
> It can be verified automatically, by running it or its tests.

> [!card]- Why does a model that writes good code do more than programming?
> Much knowledge work (research, data analysis, visualisation) can be expressed as code.

> [!card]- What changed in 2023 with SWE-bench?
> The task moved from generating code to solving an issue in a real repository.

> [!card]- What did "On the Naturalness of Software" find?
> Code is very regular, even more so than natural language.

> [!card]- Why does the regularity of code suit language models?
> Regular text is predictable, and statistical language models learn predictable patterns well.

> [!card]- Why did SWE-agent argue code generation is not enough for GitHub issues?
> Real engineering needs finding code, understanding context, editing, running tests, iterating.

> [!card]- What is SWE-agent's Agent-Computer Interface?
> A layer of LM-friendly commands and LM-friendly feedback between the LM agent and the computer.

> [!card]- What is the layer of LM-friendly commands and feedback between an LM agent and the computer called?
> The Agent-Computer Interface (ACI), introduced by SWE-agent.

> [!card]- Why could mini-swe-agent drop SWE-agent's custom interface?
> Modern LLMs can use standard developer tools, such as bash, directly.

> [!card]- What makes mini-swe-agent minimal?
> About 100 lines of core code, bash only, minimal scaffolding, a simple action-observation loop.

> [!card]- What are the three calls inside a coding agent's loop, as in mini-swe-agent?
> Query the model, parse the action, execute it.

> [!card]- Why does native tool calling make the parse step unnecessary?
> The API returns the command in a structured field instead of free text.

> [!card]- What changed in mini-swe-agent v2 (February 2026)?
> Native tool calling became the default.

> [!card]- How does mini-swe-agent execute each command?
> Independently, in a new subprocess (a fresh shell).

> [!card]- Why does a `cd` in one mini-swe-agent command not carry over to the next?
> Each command runs in a fresh shell; only changes on disk persist.

> [!card]- What is mini-swe-agent's memory?
> An append-only message list, resent in full at every call.

> [!card]- How do trajectory and memory relate in mini-swe-agent?
> They are the same: the message history is the trajectory.

> [!card]- Does mini-swe-agent's recommended workflow fix the order of its actions?
> No. It is a suggestion in the prompt; the LLM picks each action and how many cycles to run.

> [!card]- How do Claude Code and OpenCode manage long trajectories?
> Automatic compaction into summaries; Claude Code also keeps persistent project memory.

> [!card]- What do Claude Code, Codex and OpenCode add to the basic loop?
> Distinct tools, subagent delegation, context management, permission and security checks, retries.

> [!card]- True or false: mini-swe-agent has dedicated read_file, edit_file and run_tests tools.
> **False.** Its single tool is bash; reading, editing and testing are shell commands.

> [!card]- True or false: mini-swe-agent uses history processors to filter its context.
> **False.** Full SWE-agent has history processors; mini-swe-agent keeps an append-only history.

> [!card]- True or false: Agentless shows that coding agents are useless.
> **False.** It shows agents should be compared against a strong fixed pipeline.

> [!card]- True or false: AlphaCode is not an agent because it never runs its programs.
> **False.** It runs them to cluster by output, but a fixed pipeline uses the results instead of the model.

> [!card]- True or false: mini-swe-agent is fundamentally a different kind of agent from Claude Code.
> **False.** Same core loop; it strips away the engineering around it.

> [!card]- Multiple selection: which follow a sequence fixed in advance by a developer? (a) Agentless (b) AlphaCode (c) mini-swe-agent (d) a plan, implement, review, revise pipeline
> (a), (b), (d). mini-swe-agent's model chooses its own actions.

> [!card]- Multiple selection: which are in mini-swe-agent's observation? (a) stdout (b) stderr (c) the return code (d) a summary of older steps
> (a), (b), (c). It keeps no summaries: the full history is resent.

## Links

- **Course:** [[AGAI - Overview|Course overview]]
- **Lab:** [[AGAI-Lab05 - Coding Agents and Exam Revision]] (mini-swe-agent at code level: classes, ending conditions, reasoning and memory variants)
- **Same day:** [[AGAI-L13b - Governance of Agentic Processes]] (guest lecture, part II)
- **Related lectures:** [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems]] (ReAct, the harness and its gate), [[AGAI-L08 - Tools, Memory and Planning]] (growing prompt, compaction), [[AGAI-L11 - Agentic AI Evaluation]] (SWE-bench, leaderboards), [[AGAI-L06b - What Would Make a Chatbot an Agent]] (agentic workflow against autonomous agent)
- **Concepts:** [[Coding Agent]], [[ReAct]], [[LLM Agent]], [[Agent Harness]], [[Agent Memory]], [[Tool Calling]], [[SWE-bench]], [[Agent Evaluation]], [[Large Language Models (LLM)]]
- **Source:** Agentic Artificial Intelligence, Lecture 13 part I, "Coding agent(s)", F. P. Santos, UvA, 8 December 2026.
- **Works cited:** Y. Li et al., "Competition-level code generation with AlphaCode", *Science* 378(6624), 2022. C. S. Xia, Y. Deng, S. Dunn and L. Zhang, "Agentless: Demystifying LLM-based software engineering agents", arXiv:2407.01489, 2024. A. Hindle, E. T. Barr, M. Gabel, Z. Su and P. Devanbu, "On the naturalness of software", ICSE 2012. A. V. Aho, M. S. Lam, R. Sethi and J. D. Ullman, *Compilers: Principles, Techniques, & Tools*, 2nd edition. J. Yang et al., "SWE-agent: Agent-computer interfaces enable automated software engineering", NeurIPS 2024. mini-swe-agent, https://mini-swe-agent.com, and its prompt `src/minisweagent/config/mini.yaml`. The minimal agent tutorial, https://minimal-agent.com.
