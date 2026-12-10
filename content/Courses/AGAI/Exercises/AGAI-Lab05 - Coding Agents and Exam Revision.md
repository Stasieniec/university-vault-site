---
type: exercise
course: 5204AGAI6Y
week: 7
source: "Lab 5 notebook (werkcollege, 9 Dec 2026)"
concepts:
  - "[[Coding Agent]]"
  - "[[LLM Agent]]"
  - "[[Agent Harness]]"
  - "[[Tool Calling]]"
  - "[[Agent Memory]]"
  - "[[Chain-of-Thought Prompting]]"
  - "[[ReAct]]"
  - "[[Model Context Protocol (MCP)]]"
  - "[[Multi-Agent System]]"
  - "[[SWE-bench]]"
  - "[[Agent Evaluation]]"
status: complete
---

# AGAI-Lab05: Coding Agents and Exam Revision

> [!abstract] In short
> What does a real coding agent look like with everything around the model stripped away? mini-swe-agent is a [[Coding Agent|coding agent]] of about 100 lines of Python: bash is its only tool, its memory is a list of messages, and its loop is [[ReAct]] (thought, one command, observation) until the model runs a "submit" command or a limit is hit. The lab runs it on a toy repository with two bugs, subclasses it to switch how reasoning is prompted (chain-of-thought, none, a plan) and how memory is built (full history, trimming, notes written by code), and tries a stronger model. The last questions revise tool calling, memory policies, MCP, orchestration and the evaluation of coding agents on [[SWE-bench]].
>
> Coding agents get two multiple-choice questions and one open question on the final, from [[AGAI-L13a - Coding Agents|Lecture 13a]] and this lab; the design of mini-swe-agent and the workflow against agent distinction are in Lecture 13a. Revises [[AGAI-L07b - Reasoning in LLMs|Lecture 7b]] (CoT, plan-and-solve), [[AGAI-L08 - Tools, Memory and Planning|Lecture 8]] (tools, memory, MCP flow), [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems|Lecture 10]] (MCP, orchestration, the harness) and [[AGAI-L11 - Agentic AI Evaluation|Lecture 11]] (SWE-bench, pass@k).

> [!warning] About the numbers
> The results are from one run of the notebook on 2026-12-07 through the UvA API, with `gpt-4o-mini` and then `gpt-5.4-mini`, at temperature 0. Runs vary even at temperature 0: another run can need more or fewer calls, or fail where this one succeeded.

## mini-swe-agent: model, environment, agent

Three components, combined by the user:

- a **model**, which sends the messages to the LLM and turns the reply into **actions** (bash commands);
- an **environment**, which executes them. `LocalEnvironment` runs each command in a new shell (an independent subprocess) on the local machine, in the repository's folder, so a `cd` or `export` does not carry over to the next command. Nothing stops a command from touching files elsewhere, so real use runs in a container (a [[Docker]] environment);
- an **agent**, `DefaultAgent`, which runs the loop and keeps the messages.

What keeps it small:

- **Bash is the only tool.** A shell can already list, read, edit and run everything, so the model works as a developer at a terminal would.
- **Memory is a plain list of messages** (system prompt, task, then replies and observations), all resent at every call: the "growing prompt" of [[AGAI-L08 - Tools, Memory and Planning|Lecture 8]]. The list is linear and is also the trajectory: exactly what the model saw.
- **Two ways to call the tool**, set by configuration files. In `mini_textbased.yaml` the model writes its command as text in a fenced block marked `mswea_bash_command`, found by a regular expression: **prompt-based tool calling**, as in Lab 3. In `mini.yaml` the command comes back as a **native tool call** to a function `bash(command)` with a JSON schema. See [[Tool Calling]].

With strong models it resolves more than 74% of SWE-bench Verified (the project's figure). [[SWE-bench]] is a benchmark of real GitHub issues: the agent gets a repository and an issue and must produce a patch that resolves it; Verified is a subset checked by humans to be solvable (Q6).

## The tiny buggy repository

Each run gets a fresh temporary folder with `stats.py`:

```python
def mean(xs):
    """Average of a list of numbers; 0.0 for an empty list."""
    return sum(xs) / len(xs)

def median(xs):
    """Middle value of a list of numbers."""
    xs = sorted(xs)
    mid = len(xs) // 2
    if len(xs) % 2 == 0:
        return (xs[mid] + xs[mid + 1]) / 2
    return xs[mid]
```

and `test_stats.py`, which asserts `mean([1, 2, 3]) == 2`, `mean([]) == 0.0`, `median([3, 1, 2]) == 2` and `median([4, 1, 3, 2]) == 2.5`, then prints `ALL TESTS PASSED`. Task: fix `stats.py` (not the tests) so that the tests pass.

- **`mean([])`** divides by `len([]) = 0`: `ZeroDivisionError`, although the docstring promises 0.0.
- **`median` of an even-length list** is off by one. For `[1, 2, 3, 4]`, `mid = 2`, so it averages `xs[2] + xs[3] = 3 + 4` and returns 3.5 instead of 2.5. The middle elements are `xs[mid - 1]` and `xs[mid]`.

The test file stops at the first failing `assert`, so the `median` failure only shows once `mean` is fixed. After each run the notebook runs the tests itself, so the results have two columns that can disagree: the **exit status** (what the agent claims) and **tests pass** (what is true).

## The DefaultAgent loop

```pseudo
run(task):
  messages ← [system prompt, instance prompt with the task]
  loop:
    try: step()
    on FormatError: append the error message; 3 in a row → exit "RepeatedFormatError"
    on Submitted / LimitsExceeded: append the exit message
    stop when the last message has role "exit"

step():  execute_actions(query())

query():
  if n_calls ≥ step_limit or cost ≥ cost_limit: raise LimitsExceeded
  n_calls ← n_calls + 1
  message ← model.query(messages)       // LLM call, then parse the actions
  append message

execute_actions(message):
  for each action: output ← env.execute(action)
  append one observation message per output
```

**The observation template** turns each result into the next user message: `<returncode>0</returncode>` and `<output>...</output>`. Very long outputs are cut to their beginning and end, with a warning to use a narrower command.

**A run ends** in one of three ways (with this lab's settings; a wall-time limit also exists, unset here):

- **Submitted:** the model runs `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`. The environment sees that the first output line is the sentinel (with return code 0) and stops the run. The model alone decides the task is done; nothing in the loop runs the tests.
- **LimitsExceeded:** the step limit (here 15 LLM calls) or the cost limit. A rejected reply also counts as a call.
- **RepeatedFormatError:** three replies in a row without a valid action.

`FormatError`, `Submitted` and `LimitsExceeded` are Python exceptions raised inside a step; `run` catches them and appends a message with role "exit", which ends the loop.

This is the [[ReAct]] loop: THOUGHT, command, observation. Everything except the model call is the [[Agent Harness|harness]].

### The original agent on the toy task

The original prompt asks for a THOUGHT and exactly one command, recommends a workflow (read, reproduce, edit, verify, test edge cases, submit) and shows example commands, including edits with `sed -i 's/old/new/'`.

With `gpt-4o-mini` this run **failed**: 15 calls, `LimitsExceeded`, tests failing, 30,120 prompt tokens in total. It read `stats.py`, diagnosed both bugs correctly, and edited with `sed`, a command-line tool that replaces text matching a pattern (`s/pattern/replacement/`).

- The first edit failed visibly: the pattern contains `/` (the division), which clashes with sed's `/` delimiter, so sed stopped with an error and return code 1. The model read the error and switched the delimiter to `|` at once.
- The second edit returned 0 and printed nothing, but changed only `mean`: the `median` pattern matched nothing.
- For the remaining calls it alternated between running the tests (the median assertion fails) and running "the fix" again, sometimes searching for the corrected line it believed it had written.

It never read the file again, so it never saw that the edit had not happened. A return code of 0 only says that the command ran. Each of the 15 calls also resent the whole history, long instructions included.

> [!question] Q1 Tools. (a) In the text-based mode, how does the harness find the command in the model's reply? What happens if a reply contains no command, or two? (b) With native tool calling, where is the command in the model's reply? Give one advantage of native tool calling.

**(a)** A regular expression finds the fenced block marked `mswea_bash_command`; exactly one is required. With zero or two, nothing runs: parsing raises a `FormatError`, and the model gets a message saying how many actions were found, with an example of the right format. The rejected reply still counts towards the step limit, and three format errors in a row end the run.

**(b)** In the `tool_calls` field of the assistant message, separate from the text: an id, the function name `bash` and the arguments as a JSON string, `{"command": "..."}`. The result goes back as a `tool` message with the matching `tool_call_id`. Advantage: nothing has to be dug out of free text; name and arguments come in a fixed structure that code can check, and models are trained to produce it.

Native calling does not force the model to call the tool. In this run `gpt-4o-mini` with native tools answered three times in plain text with a ` ```bash ` block and no tool call, and the run ended after 3 calls with `RepeatedFormatError`. Replies 2 and 3 repeat the native prompt's example response word for word, then add the ` ```bash ` block. On a format error only the error message is appended to the history; the rejected reply is dropped, so the model never sees what it wrote.

## Extending the agent by subclassing

mini-swe-agent is changed by **subclassing**. `RevisionAgent(DefaultAgent)` adds two switches and keeps the loop, parsing, environment and limits. Its system prompt is short: one bash command per reply, **edit a file by rewriting it completely with `cat <<'EOF' > file.py ... EOF`**, submit with the sentinel when done.

**Reasoning switch** (fills `{{reasoning_instructions}}` in the system prompt, by overriding `get_template_vars`):

- `cot`: before the command, a short THOUGHT (what you have learned, why this command is next);
- `none`: the command block only;
- `plan`: a numbered PLAN of 3 to 5 steps in the first reply, then which step each command is for.

**Memory switch** (overrides `query`): the model receives `build_context(history)`, while `self.messages` keeps the full history; the last context sent is kept in `self.last_context` (the model's reply is appended to that same list, so its last message is the reply to the context). A step is a reply plus its observation; all runs keep 1 step.

- `full`: the whole history;
- `trim`: system prompt, task, "(k earlier messages were removed from your context.)" and the last step;
- `notes`: like `trim`, with the removed messages replaced by notes written by code: every command already run (first line, with return code) and the last content seen of every file printed with `cat <file>`.

### Results

Columns: the exit status; whether the tests pass (checked by the notebook afterwards); LLM calls; **prompt tokens** summed over all calls (the history is resent every time, so this grows much faster than the conversation); **output tokens**, what the model wrote.

| run (gpt-4o-mini) | exit | tests | calls | prompt tok | output tok |
|---|---|---|---|---|---|
| original | LimitsExceeded | fail | 15 | 30,120 | 1,695 |
| original, native tools | RepeatedFormatError | fail | 3 | 2,622 | 180 |
| cot / full | Submitted | pass | 4 | 1,879 | 394 |
| none / full | Submitted | pass | 2 | 572 | 195 |
| plan / full | Submitted | pass | 5 | 2,798 | 324 |
| cot / trim | Submitted | pass | 4 | 1,305 | 378 |
| cot / notes | Submitted | pass | 4 | 1,570 | 391 |

The model that failed with the original prompt succeeded in every `RevisionAgent` configuration. The most visible difference is the editing instruction: rewriting the whole file cannot silently match nothing. (The prompts also differ in length and workflow, so one run does not isolate the cause.)

- **cot:** read the file, rewrite it, run the tests, submit. Its THOUGHT said "the mean function seems correct", and the rewrite fixed `mean` anyway: reasoning and action did not match.
- **none:** it **never read the file**. It wrote a new `stats.py` from memory (renamed arguments, no docstrings, an unrequested `mode` function, `mean([])` returning the integer 0) and **submitted without running the tests**. They passed, because the model knows what a mean and a median are and `0 == 0.0` in Python. Correct this time, unverified.
- **plan:** a five-step plan (read, run tests, fix, rerun, submit), then "I am now on step 2" and so on; one call more than cot.

> [!question] Q2 Reasoning. (a) Which prompting techniques of the course do the modes `cot` and `plan` correspond to? (b) Did `cot` need fewer LLM calls than `none`? Give one reason why a written THOUGHT can be useful even when it does not reduce the number of calls.

**(a)** `cot` is zero-shot [[Chain-of-Thought Prompting|chain-of-thought]] (an instruction to reason first, with no worked examples); inside the loop it is the Thought of [[ReAct]]. `plan` is **plan-and-solve** ([[AGAI-L07b - Reasoning in LLMs|Lecture 7b]]): first a plan that splits the task into subtasks, then its execution, so fewer steps are skipped. Here the plan is followed inside the ReAct loop, which can still react to observations.

**(b)** No: 4 calls against 2. `none` saved calls by skipping the reading and the testing, so it submitted without evidence. A THOUGHT is useful because it makes the trajectory **inspectable**: a person can see why each command was chosen and where it went wrong (the original run's thoughts show it believed its `sed` edit had worked). It also ties each observation to the next action ("the tests pass, so submit"), and it can expose a mismatch between reasoning and action, as in the cot run. The price is output tokens: 394 against 195.

**What `trim` and `notes` sent at the last call:** both sent the system prompt, the task, a note in place of the removed messages, and the last step (the test run with ALL TESTS PASSED); the model answered with the submit command. `trim`'s note was "(4 earlier messages were removed from your context.)". The note of `notes` (file content abridged):

```text
NOTES kept by the harness (older messages were removed).
Commands already run:
- cat stats.py   (returncode 0)
- cat <<'EOF' > stats.py   (returncode 0)
Last content seen of stats.py:
def mean(xs): ... return sum(xs) / len(xs)
def median(xs): ... return (xs[mid] + xs[mid + 1]) / 2
```

That "last content seen" is the **old, buggy file**: the notes only parse `cat <file>` outputs, and the heredoc rewrite is a different command.

> [!question] Q3 Memory. (a) Which context policy of the course does each of `full`, `trim` and `notes` implement? (b) In your run with `trim`, what did the agent lose, and what did it do as a consequence? (c) Name one benefit and one drawback of notes written by code, compared with an LLM-generated summary.

**(a)** In [[Agent Memory|Lecture 8]]'s terms: `full` is the unmanaged growing prompt, which on a long task outgrows the context window and suffers from context rot (recall gets worse as the context grows), besides costing more every call. `trim` is **trimming**, which differs from truncation: the system prompt and the task always stay, and only older steps are cut by age. `notes` is **note-taking** by code, on top of trimming.

**(b)** From the third call it lost the original file content, then its own rewrite; at the last call it saw only the test run. Here that changed nothing: the file was already fixed and tested, and "ALL TESTS PASSED" was enough to submit, in 4 calls like `full` but with fewer prompt tokens (1,305 against 1,879). On a longer task, an agent that needs an older observation must run the command again, or acts without it.

**(c)** Benefit: **exact and cheap**. A parser copies commands, return codes and file contents verbatim, cannot invent a fact and needs no LLM call. Drawback: it captures **only what it was written for**, so it needs maintenance and someone has to decide which facts count, as with the Coin House notes of Lecture 8. Here it kept the stale buggy file as fact, and it records what was seen without what it meant (no "median is off by one"). An LLM summary handles open-ended content and keeps the meaning, but costs a call and can drop or invent details.

## A stronger model, and your own agent

The same experiments with `gpt-5.4-mini`, one of the models the mini-swe-agent developers recommend:

| run (gpt-5.4-mini) | exit | tests | calls | prompt tok | output tok |
|---|---|---|---|---|---|
| original | Submitted | pass | 4 | 4,404 | 467 |
| cot / full | Submitted | pass | 3 | 1,546 | 356 |
| none / full | Submitted | pass | 3 | 1,038 | 217 |
| plan / full | Submitted | pass | 4 | 2,043 | 387 |
| cot / trim | Submitted | pass | 4 | 1,465 | 427 |
| cot / notes | Submitted | pass | 4 | 1,527 | 410 |

Neither model made a format error in the text-based runs. `gpt-5.4-mini` usually read **the tests as well as the code**, often **chained the rewrite and the test run in one command**, and ran the tests before submitting in every configuration, `none` included. With the original prompt it rewrote the file through a short Python script and passed in 4 calls. The switches hardly mattered for it (3 or 4 calls each): the task is too short for trimming to remove anything still needed.

**MyAgent** is an empty subclass for one's own experiments; each overridden method changes one part of the harness:

- `execute_actions`: a **gate** that blocks or asks about dangerous commands (`rm -rf`, `git push`), the allow, block or ask gate of [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems|Lecture 10]];
- `build_context`: an LLM-written summary of old steps (summarisation);
- end of `run` plus `get_template_vars`: write a lesson after a task and read it before the next, as in [[Reflexion]];
- a second agent that reviews the fix (Q5).

## MCP, multi-agent systems and evaluation

> [!question] Q4 MCP. The tests of a large project can only be run through an MCP server offering a tool `run_tests(path)`, and we add MCP support to mini-swe-agent. (a) What are the MCP host, client and server? (b) Which requests does the client send to learn that `run_tests` exists, and to run it?

**(a)** **Host:** mini-swe-agent, the application that runs the loop, contains the model and decides what to call. **Client:** a connection inside it to that one server. **Server:** the separate program in front of the test infrastructure, which exposes `run_tests(path)` and runs it. The LLM never speaks MCP: the host describes the tool to it, parses its call and hands it to the client.

**(b)** After the `initialize` handshake, **`tools/list`** (the response describes `run_tests` and its input schema), then **`tools/call`**. Both are JSON-RPC 2.0 requests of [[Model Context Protocol (MCP)|MCP]] (ids illustrative):

```json
{"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}
{"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "run_tests", "arguments": {"path": "tests/test_stats.py"}}}
```

The response carries the same id and a `result` with the test output as text content, which becomes the next observation.

> [!question] Q5 Multi-agent systems. A developer `RevisionAgent` edits `stats.py`; a tester may only run the tests and reports failures to the developer. Our Python code passes the messages between them. (a) Is this orchestration centralised or decentralised? Who should decide that the task is done? (b) One advantage over the single agent, and one way it can fail.

**(a)** **Centralised**: our code is the orchestrator, deciding who acts when and carrying every message. In [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems|Lecture 10]]'s terms that buys easy coordination, monitoring and control, at the price of a bottleneck and a single point of failure. It is also sequential, and static (roles and order are fixed; only the number of rounds depends on results). The developer should not decide on its own work: the single-agent runs show a model submitting untested (`none`) and one convinced a failed edit worked (`sed`). "Done" should rest on the tester's report of a passing run, or better on the orchestrating code running the tests itself, a check that depends on no model.

**(b)** Advantage: **separated roles**. The verifier is independent of the author, so "done" is backed by a test run. "Fix stats.py (not the tests)" is a rule in the prompt that nothing enforces. The tester has the restriction built into its tools (it can only run the tests), and a gate could block the developer's commands that touch the test file: Lecture 10's rule in the prompt against rule in the gate.

Failures, in the categories of MAST (the Multi-Agent System Failure Taxonomy of Cemri et al., [[AGAI-Lab04 - Agent Loops and Multi-Agent Systems|Lab 4]]: system design, inter-agent misalignment, task verification):

- the report loses the key detail ("tests fail" without the traceback): inter-agent misalignment;
- endless back and forth because nobody knows when to stop: system design (unclear termination conditions);
- both accept a partial fix too early: task verification (premature termination).

Outside MAST, it also costs about twice the calls.

> [!question] Q6 Evaluation and leaderboards. (a) What does SWE-bench measure, and when is a task counted as solved? (b) Why does running every model in the same minimal harness make the bash-only leaderboard a fairer comparison of models? One thing it does not tell you. (c) The same configuration can need 6 calls in one run and 10 in another, or fail. Besides a single success rate, what would you report? (d) Compare the two models' rows: two differences, and why the table is not enough to call one the better coding agent.

**(a)** [[SWE-bench]] (Jimenez et al., ICLR 2024) gives a model a codebase and a real GitHub issue and asks for a patch that resolves it; the score is the issue resolution rate. A task is solved when the patch, applied to the repository, makes the tests that check the issue pass. (From the SWE-bench paper: the tests the real fix made pass must now pass, and those that passed before must still pass.) Verified is a human-verified subset of solvable tasks.

**(b)** With the harness (prompt, tool, memory, limits) held fixed, score differences come from the model alone; no model gets tools or prompts tuned to it, and a minimal harness is easy to reproduce. It does not tell how well a model does in the best harness for it, the cost and time per task, reliability across runs, or performance on other kinds of tasks. Lecture 11's Holistic Agent Leaderboard evaluates agents along three separate dimensions (model, harness and benchmark).

**(c)** Lecture 11 separates three things to evaluate ([[Agent Evaluation]]), and a fair comparison reports all three over several runs per configuration:

- **Outcome:** the success rate over the runs. On outcome alone, `none` (tests pass) scores as well as `cot`.
- **Process:** whether the steps were sensible, read from the trajectories. `none` fails here: it never read the file and never ran the tests, so its success was unverified luck. Outcome-only scoring hides exactly that.
- **Reliability:** **pass@k**, the probability that at least one of $k$ attempts succeeds, and **pass^k**, that all $k$ succeed. Frontier models mostly report pass@1. As $k$ grows, pass@k rises and pass^k falls; at $k = 1$ both equal the single-attempt success rate $p$.

Also **cost**: the spread of calls and tokens. "AI Agents That Matter" (Lecture 11) criticises benchmarks that do not report costs, because a slightly more accurate agent at many times the cost then looks strictly better.

(Outside the course material, assuming independent attempts that each succeed with probability $p$:)

$$\text{pass@}k = 1 - (1-p)^k \qquad \text{pass}^k = p^k$$

For $p = 0.6$, $k = 3$: pass@3 $= 1 - 0.4^3 = 0.936$, pass^3 $= 0.6^3 = 0.216$. An assistant someone relies on every time needs a high pass^k; pass@k suffices when a correct attempt can be recognised, for example by running the tests.

From **observed** attempts, as the mock final's key computes it (Q22): an agent that fixes an issue in 1 of 4 attempts has pass@4 = 1 on that issue (at least one attempt succeeded) and pass^4 = 0 (not all did). For deployment, where a user gets one attempt, pass^k (or pass@1) matters more.

**(d)** In this run: with the original agent `gpt-4o-mini` failed (15 calls, stuck on `sed`) and `gpt-5.4-mini` passed in 4; `gpt-5.4-mini` always tested before submitting, `gpt-4o-mini` with `none` did not; `gpt-5.4-mini` usually read the tests too and chained edit and test. Not enough for a verdict: one run per row on one toy task; the original-agent gap comes from one `sed` mistake another run may not make; with `RevisionAgent` both solved everything in similar numbers of calls; token prices differ, so equal tokens are not equal cost. A claim needs many tasks (a benchmark), several runs each, and reliability and cost reported.

## What to be able to answer

- The three components; bash as the only tool; memory as a message list; text-based against native tool calling.
- The two bugs and why the tests fail.
- `run`, `step`, `query`, `execute_actions`; the observation; the three exits; who decides "done".
- Format errors: what the model gets back, what they cost.
- cot as zero-shot CoT and ReAct's thought, plan as plan-and-solve; what `none` skips.
- full, trim, notes as the growing prompt, trimming and note-taking; code notes against an LLM summary.
- MCP host, client, server; `tools/list` and `tools/call`.
- Developer and tester: centralised orchestration, who decides done, failure modes.
- SWE-bench, the bash-only leaderboard; outcome, process and reliability; pass@k and pass^k, from a formula and from observed attempts; cost.

## Exam questions

> [!exam]- Open question: A coding agent runs a loop in which the model writes a short thought and one bash command in a fenced block, a harness executes the command and returns its return code and output, and the model ends the run by printing a special sentinel string. (a) Which loop of the course is this, and what plays the role of each of its three parts? (3 points) (b) A reply contains two command blocks. What does the harness do, and what does it cost? (2 points) (c) Name the ways a run can end, and say who decides that the task is done. Why can that be a problem? (3 points) (d) Give one advantage of native tool calling over this text-based format. (2 points)
> **Key points:** ReAct: thought = reasoning text, action = the bash command, observation = return code and output; two blocks: nothing executed, a format error message goes back to the model, the call counts towards the step limit, three in a row end the run; ends: model submits the sentinel, step or cost limit, repeated format errors; the model decides done and nothing checks the tests, so it can submit unverified or after a failed edit; native: structured tool call with name and JSON arguments, no parsing of free text.
>
> **(a)** [[ReAct]]: thought, action, observation. The thought is the written reasoning before the command; the action is the single bash command; the observation is the formatted result (`<returncode>` and `<output>`), added to the messages for the next call.
>
> **(b)** Exactly one command is required, so no command is executed. Parsing raises a format error, and the harness sends the model a message saying it found 2 actions and showing the right format. The rejected reply still uses one LLM call of the step limit, and three format errors in a row end the run.
>
> **(c)** The model runs the sentinel command (submitted); the step limit or cost limit is reached; three consecutive format errors. Only the first is a claimed success, and the model alone decides it: nothing in the loop runs the tests, so an agent can submit without testing, or after an edit that silently did nothing (a return code of 0 only means the command ran). An external check, such as running the tests in the harness, is needed to know.
>
> **(d)** The command comes back as a structured tool call (function name, JSON arguments, an id) separate from the text, so no command has to be found in free text and code can validate it. (It does not force the model to call the tool.)

> [!exam]- Open question: A coding agent resends its whole message history at every call. Three alternatives are tested: trim (system prompt, task and the last step), notes (trim plus notes written by code: the commands already run with their return codes, and the last output of every `cat <file>` command), and an LLM-written summary of the old steps. (a) Name the context policy each implements. (2 points) (b) What does trim lose, and when does that change the agent's behaviour? (3 points) (c) The agent first reads the file with `cat stats.py`, then rewrites it with a heredoc (`cat <<'EOF' > stats.py`). What do the code notes now show about stats.py, and what does this illustrate? (3 points) (d) When would you prefer the LLM summary? (2 points)
> **Key points:** full: unmanaged growing prompt; trim: trimming; notes: note-taking by code; summary: summarisation; trim loses older observations such as file contents and error messages, harmless when the last step suffices, otherwise re-running commands or acting blind; notes show the old buggy file because only `cat <file>` is parsed: code notes are exact but capture only what the parser was written for, and can be stale; summary when observations are open-ended and no parser can be written, at the cost of an LLM call and possible errors.
>
> **(a)** Resending everything: the unmanaged growing prompt. Trim: trimming. Notes: note-taking with notes written by code (on top of trimming). The LLM summary: summarisation.
>
> **(b)** Every observation older than the last step: the original file content, earlier error messages, its own edits. If the last step is enough for the next decision (for example "ALL TESTS PASSED", then submit), nothing changes and the prompts are smaller. If the agent needs an older fact, it must run the command again or act without it: editing blind, or repeating work it can no longer see.
>
> **(c)** The content seen by the first `cat stats.py`, the buggy version, labelled as the last content seen. The heredoc rewrite is not a `cat <file>` command, so the parser never updated the note. Code notes are exact for what they parse but only capture what the parser was written for; they can show stale information as fact.
>
> **(d)** When observations are open-ended and no fixed parser can capture what matters (for example long logs or free-text discussion), or when the meaning matters ("median is off by one"). The summary costs an extra LLM call and can drop or invent details.

> [!exam]- Open question: A coding agent is extended with MCP: the project's tests can only be run through an MCP server offering a tool run_tests(path). (a) Name the MCP host, client and server in this setup. Does the LLM talk to the server? (3 points) (b) Which JSON-RPC requests does the client send to discover the tool and to run it? Write the second one. (3 points) (c) Two agents now work together: a developer edits the code and a tester only runs the tests, with Python code passing their messages. Is the orchestration centralised or decentralised, and who should decide that the task is done? (4 points)
> **Key points:** host: the coding agent application running the loop, containing the model and the client; client: one connection inside it to that server; server: the program exposing run_tests; the LLM never speaks MCP, the host relays; tools/list, then tools/call with name and arguments; centralised (the code is the orchestrator); done decided by a verified test result, by the orchestrating code, never by the developer alone.
>
> **(a)** Host: the coding agent (the application that runs the loop, contains the model and decides what to call). Client: a connection inside the host to that one server. Server: the separate program that exposes `run_tests(path)` and runs the tests. The LLM does not talk to the server: the host describes the tool to the model, parses the model's call, and the client sends the request.
>
> **(b)** `tools/list` to discover the tools (after `initialize`), then `tools/call`:
> `{"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "run_tests", "arguments": {"path": "tests/"}}}`
> The response has the same id and a `result` with the output as text content.
>
> **(c)** Centralised: the Python code is the orchestrator, deciding who acts when and carrying every message. The developer should not decide alone, because it judges its own work and can submit untested or after a failed edit. The decision should rest on the tester's report of a passing test run, or on the orchestrating code running the tests itself, which does not depend on any model.

> [!exam]- Open question: (a) What does SWE-bench measure, and what is its score? (2 points) (b) A leaderboard runs every model inside the same minimal bash-only agent. Why is this a fairer comparison of models, and name one thing it does not tell you. (3 points) (c) An agent configuration is run 3 times on one task and succeeds twice. What are its pass@3 and pass^3 on this task, and what does each measure? (3 points) (d) Which of the two matters more for a coding assistant a developer relies on every day? (2 points)
> **Key points:** real GitHub issues: given a codebase and an issue, generate a patch that resolves it; issue resolution rate; same harness, so score differences come from the model, nothing tuned per model, reproducible; does not tell best harness performance, cost and tokens, reliability, other task types; pass@3 = 1 (at least one of the 3 succeeded), pass^3 = 0 (not all succeeded); pass^k for daily reliance.
>
> **(a)** Whether a model (agent) can resolve real software issues: given a codebase and a GitHub issue, it must generate a patch that resolves the described problem, checked by running the repository's tests (from the SWE-bench paper). Score: the issue resolution rate (%).
>
> **(b)** The harness (prompt, tool, memory, limits) is the same for all, so differences in score come from the models alone, and no model gets a harness tuned to it. It does not tell how well a model does in the best harness for it, what a solved task costs in tokens and time, or how reliable the model is across repeated runs.
>
> **(c)** pass@3 = 1: at least one of the three attempts succeeded. pass^3 = 0: not all three succeeded. pass@k measures whether at least one of $k$ attempts succeeds, pass^k whether all $k$ do. (With a per-attempt success probability $p$ and independent attempts, the expected values are $1-(1-p)^k$ and $p^k$.)
>
> **(d)** pass^k: a developer relying on the assistant every time needs it to succeed consistently, and pass^k drops fast when single attempts are unreliable. pass@k fits when a correct attempt can be recognised and picked (for example by running the tests).

> [!exam]- Multiple choice: A text-based coding agent requires exactly one command block per reply. The model replies with an explanation and two command blocks. What happens? (a) Both commands run, in order (b) Only the first command runs (c) No command runs; the model gets a format error message and the call counts towards the step limit (d) The run ends immediately with an error
> **Answer: (c).** The parser requires exactly one action; the reply is rejected and the model is told the right format. Only three format errors in a row end the run.

> [!exam]- Multiple choice (select all that apply): Which statements about pass@k and pass^k are correct? (a) pass@k is the probability that at least one of k attempts succeeds (b) pass^k is the probability that all k attempts succeed (c) For independent attempts, k > 1 and a per-attempt success probability strictly between 0 and 1, pass^k is lower than pass@k (d) pass@k decreases as k grows
> **Answer: (a), (b) and (c).** More attempts make at least one success more likely, so pass@k grows with k, while pass^k shrinks; under those conditions they differ.

## Flashcards

> [!card]- What are the three components of mini-swe-agent?
> A model (calls the LLM, parses actions), an environment (runs them), an agent (the loop and messages).

> [!card]- Why is bash enough as the only tool for a coding agent?
> A shell can already list, read, edit and run everything a developer needs.

> [!card]- How is mini-swe-agent's memory stored?
> As a plain list of messages, resent in full at every LLM call.

> [!card]- In text-based mode, how does mini-swe-agent find the command in a reply?
> A regular expression finds the one fenced block marked mswea_bash_command.

> [!card]- What happens when a text-based reply contains zero or two command blocks?
> Nothing runs; a format error message goes back to the model.

> [!card]- With native tool calling, where is the command in the model's reply?
> In the tool_calls field: function bash with JSON arguments {"command": ...} and an id.

> [!card]- Does native tool calling guarantee that the model calls the tool?
> No: a model can still answer in plain text, which the harness rejects.

> [!card]- How does a mini-swe-agent run end with Submitted?
> The model runs echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT; the environment detects it and stops.

> [!card]- Who decides that a mini-swe-agent task is done?
> The model, by submitting; nothing in the loop runs the tests.

> [!card]- Why does a return code of 0 not prove that a sed edit worked?
> It only says the command ran; a pattern that matches nothing also returns 0.

> [!card]- Which course technique does a THOUGHT before each command implement?
> Zero-shot chain-of-thought, which is the Thought of ReAct.

> [!card]- Which course technique does "write a numbered plan first, then follow it" implement?
> Plan-and-solve.

> [!card]- Why can a written THOUGHT help even when it does not save calls?
> It makes the trajectory inspectable and links each observation to the next action.

> [!card]- What can a coding agent skip when told not to reason?
> Reading the code and running the tests, so it can submit unverified.

> [!card]- Which context policies do RevisionAgent's full, trim and notes modes implement?
> The growing prompt, trimming, and note-taking by code.

> [!card]- Why did Lab 5's code notes show the old, buggy stats.py?
> Their file contents come only from cat <file> outputs; the heredoc rewrite is not one.

> [!card]- In mini-swe-agent with an MCP test server, what are host, client and server?
> Host: the agent application; client: its connection to the server; server: the program offering run_tests.

> [!card]- Which MCP requests discover and run a tool?
> tools/list, then tools/call with the tool's name and arguments.

> [!card]- Developer and tester agents with Python passing messages: what kind of orchestration?
> Centralised: the code is the orchestrator.

> [!card]- Who should decide that a developer and tester team is done?
> A verified test run, ideally checked by the orchestrating code itself.

> [!card]- What does SWE-bench measure?
> Whether an agent can produce a patch that resolves a real GitHub issue in a codebase.

> [!card]- Why does a bash-only leaderboard compare models more fairly?
> Every model runs in the same harness, so score differences come from the model.

> [!card]- Why does outcome-only scoring miss an agent that submitted without running the tests?
> It scores only the result; process evaluation of the trajectory shows the work was unverified.

> [!card]- What is the difference between pass@k and pass^k?
> pass@k: at least one of k attempts succeeds; pass^k: all k succeed.

> [!card]- Why should mini-swe-agent run in a container for real use?
> Locally, commands run on your machine and nothing keeps them in the folder.

> [!card]- True or false: in mini-swe-agent, the harness runs the tests before accepting a submission.
> **False.** The model's sentinel command ends the run; nothing checks the tests.

> [!card]- True or false: a rejected reply without a valid command still counts towards the step limit.
> **True.** The LLM call happened, so it is counted.

> [!card]- True or false: in RevisionAgent's trim mode, older messages are deleted from self.messages.
> **False.** Only what is sent changes; self.messages keeps everything.

> [!card]- Multiple selection: which end a mini-swe-agent run? (A) the submit sentinel (B) the step limit (C) three format errors in a row (D) a failing test
> **A, B and C.** A failing test is just an observation.

## Links

- **Course:** [[AGAI - Overview|Agentic AI overview]]
- **Lectures:** [[AGAI-L07b - Reasoning in LLMs]] (zero-shot CoT, plan-and-solve) · [[AGAI-L08 - Tools, Memory and Planning]] (tool calling, memory policies, MCP flow) · [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems]] (MCP roles and messages, orchestration, the harness and its gate) · [[AGAI-L11 - Agentic AI Evaluation]] (SWE-bench, pass@k, pass^k)
- **Labs:** [[AGAI-Lab03 - Reasoning, Memory and Tools]] (prompting techniques, memory strategies, prompt-based and native tool calling) · [[AGAI-Lab04 - Agent Loops and Multi-Agent Systems]] (ReAct, MCP over JSON-RPC, MAST)
- **Concepts:** [[Coding Agent]] · [[LLM Agent]] · [[Agent Harness]] · [[Tool Calling]] · [[Agent Memory]] · [[Chain-of-Thought Prompting]] · [[ReAct]] · [[Reflexion]] · [[Model Context Protocol (MCP)]] · [[Multi-Agent System]] · [[SWE-bench]] · [[Agent Evaluation]] · [[Docker]]
- **Source:** `Lab5.ipynb`, Agentic AI 2026/2027 (UvA MSc AI), Lab 5, "Wrapping up the course: Coding Agents and Exam revision", werkcollege 9 Dec 2026; mini-swe-agent 2.4.6 (mini-swe-agent.com). Run on 2026-12-07 with gpt-4o-mini and gpt-5.4-mini through the UvA AI API. SWE-agent: Yang et al. (2024); SWE-bench: Jimenez et al. (ICLR 2024).
