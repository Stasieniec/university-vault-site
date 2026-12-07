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
> An [[LLM Agent|LLM agent]] that works on a code repository: it reads files, edits them and runs commands such as the tests, in a loop, until it decides the task (a bug fix, an issue) is done.

**mini-swe-agent** is a minimal coding agent used in the course (Lab 5). Its agent class is about 100 lines of Python, its only tool is bash, and its memory is a plain list of messages. With strong models it resolves more than 74% of [[SWE-bench]] Verified (the project's own figure).

## Intuition

> [!intuition] A developer at a terminal
> The model does what a developer would do in a terminal: look at the files, run the failing test, rewrite the broken function, run the test again, then say it is finished. Bash is enough as the only tool because a shell can already list, read, edit and run everything.

## Key Properties / Variants

- **Three components** in mini-swe-agent: a **model** (sends the messages to the LLM and turns its reply into actions), an **environment** (executes the actions: on the local machine, or in a container such as a [[Docker]] environment) and an **agent** (runs the loop and keeps the messages).
- **The loop**: `run` adds the system prompt and the task, then calls `step` until an exit message appears; `step` = `query` (check the limits, call the LLM, append its reply) + `execute_actions` (run the command, append the result as an observation). It is a [[ReAct]] loop: thought, action, observation.
- **Ending**: the model submits by running `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`; the environment recognises that output and stops the run. Otherwise the step limit, the cost limit, or three format errors in a row end it. The model decides when it is done; nothing in the loop runs the tests.
- **Tool calling**: text-based (the command sits in a fenced block that a regular expression finds; anything other than exactly one block is a format error sent back to the model) or native (the API returns a structured call to `bash(command)` with a JSON schema). See [[Tool Calling]].
- **Memory**: the full history is resent at every call; a subclass can change what is sent (trimming, notes written by code), see [[Agent Memory]].
- **Extending it**: by subclassing the agent class and overriding a method (the prompt variables, what the model sees, a gate before commands run). Everything around the model is the [[Agent Harness|harness]].
- **Safety**: commands run directly on the machine unless the environment is a container; nothing enforces that the agent stays in its folder.

## Connections

- An instance of: [[LLM Agent]], with a [[ReAct]] loop
- Built from: [[Tool Calling]], [[Agent Memory]], [[Agent Harness]]
- Evaluated on: [[SWE-bench]] (the bash-only leaderboard runs every model inside mini-swe-agent), see [[Agent Evaluation]]
- Runs safely in: [[Containerization|containers]] ([[Docker]])

## Appears In

- [[AGAI-Lab05 - Coding Agents and Exam Revision]]
