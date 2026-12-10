---
type: concept
aliases: [coding agent, coding agents, mini-swe-agent, software engineering agent]
course: [AGAI]
tags: [agents, llm, coding]
status: complete
---

# Coding Agent

## Definition

> [!definition] Coding agent
> An LLM that autonomously interacts with a software environment through an iterative cycle of actions and feedback ("ReAct where the environment is software and bash are the tools").

In plain words: an [[LLM Agent|LLM agent]] that works on a code repository. It reads files, edits them and runs commands such as the tests, in a loop, until it decides the task (a bug fix, an issue) is done.

**mini-swe-agent** is a minimal coding agent used in the course (Lab 5). Its agent class is about 100 lines of Python, its only tool is bash, and its memory is a plain list of messages. With strong models it resolves more than 74% of [[SWE-bench]] Verified (the project's own figure).

**Workflow against agent:** in a workflow the steps and their order are fixed in code by the developer (it can still call tools); in an agent the LLM decides the next step from what it observes. Agents are more flexible on open-ended tasks but less predictable and more costly, so they are not always the better choice.

## Intuition

> [!intuition] A developer at a terminal
> The model does what a developer would do in a terminal: look at the files, run the failing test, rewrite the broken function, run the test again, then say it is finished. Bash is enough as the only tool because a shell can already list, read, edit and run everything.

## Key Properties / Variants

- **Three components** in mini-swe-agent: a **model** (sends the messages to the LLM and turns its reply into actions), an **environment** (executes the actions: on the local machine, or in a container such as a [[Docker]] environment) and an **agent** (runs the loop and keeps the messages).
- **The loop**: `run` adds the system prompt and the task, then calls `step` until an exit message appears; `step` = `query` (check the limits, call the LLM, append its reply) + `execute_actions` (run the command, append the result as an observation). It is a [[ReAct]] loop: thought, action, observation.
- **Ending**: the model submits by running `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`; the environment recognises that output and stops the run. Otherwise the step limit, the cost limit, or three format errors in a row end it. The model decides when it is done; nothing in the loop runs the tests.
- **Tool calling**: text-based (the command sits in a fenced block that a regular expression finds; anything other than exactly one block is a format error sent back to the model) or native (the API returns a structured call to `bash(command)` with a JSON schema). See [[Tool Calling]].
- **Memory**: a linear history, resent in full at every call, with no history processors; the message list is the trajectory, exactly what the model saw. A subclass can change what is sent (trimming, notes written by code), see [[Agent Memory]].
- **Execution**: every action is an independent subprocess (`subprocess.run`), with no persistent shell session, so `cd` and `export` do not carry over; swapping in `docker exec` sandboxes every command.
- **Why minimal helps research**: the model, rather than the scaffold, is at the centre, so results mainly reflect the model (a baseline, and the bash-only leaderboard); plain message-list trajectories suit fine-tuning and RL without overfitting to one scaffold. It guarantees no higher score and still needs a sandbox.
- **Extending it**: by subclassing the agent class and overriding a method (the prompt variables, what the model sees, a gate before commands run). Everything around the model is the [[Agent Harness|harness]].
- **Safety**: commands run directly on the machine unless the environment is a container; nothing enforces that the agent stays in its folder.

## What is not a coding agent

Systems that write code without letting the model choose its next step from feedback fall outside the definition:

- **Code completion** (Copilot inline suggestions): one call turns text into code; nothing runs, no feedback.
- **Static workflow**: the developer specifies the sequence of model calls in advance (plan, implement, review, revise); the LLM only fills predefined stages.
- **AlphaCode**: generates millions of programs, clusters those with similar outputs and submits representatives, at most 10. The programs are run, but a fixed pipeline uses the results; nothing goes back to the model.
- **Agentless**: a fixed pipeline for repository issues (localise the bug, generate patches, select the best). Lecture 13a's reading of its point: before attributing performance to agentic autonomy, compare against a strong, simple, fixed LLM pipeline.

**SWE-agent** (Yang et al., NeurIPS 2024) introduced the **Agent-Computer Interface (ACI)**: LM-friendly commands (navigate the repository, search, view, edit lines) and LM-friendly feedback between the model and the computer. mini-swe-agent superseded it: modern LLMs can use standard developer tools directly, so bash is enough. Claude Code, Codex and OpenCode run the same core loop with more engineering: many distinct tools, subagents, compaction and persistent memory, permission checks, retries.

**In the course's terms:** loop = [[ReAct]] (thought, bash command or edit, output); tools = bash, or file editing, tests, search and MCP servers in production agents; memory = the context of the run (linear in mini-swe-agent, compacted in Claude Code); protocols = [[Model Context Protocol (MCP)|MCP]] for tools and [[Agent2Agent Protocol (A2A)|A2A]] to delegate, neither in the original mini-swe-agent.

## Connections

- An instance of: [[LLM Agent]], with a [[ReAct]] loop
- Built from: [[Tool Calling]], [[Agent Memory]], [[Agent Harness]]
- Evaluated on: [[SWE-bench]] (the bash-only leaderboard runs every model inside mini-swe-agent), see [[Agent Evaluation]]
- Runs safely in: [[Containerization|containers]] ([[Docker]])

## Appears In

- [[AGAI-L13a - Coding Agents]]
- [[AGAI-Lab05 - Coding Agents and Exam Revision]]
