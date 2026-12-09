---
type: concept
aliases: [agent memory, memory in LLM agents, context engineering, context rot]
course: [AGAI]
tags: [agents, llm, memory]
status: complete
---

# Agent Memory

## Definition

> [!definition] Memory (for an agent)
> Information that can be retained or retrieved to guide decisions. For an LLM agent, **short-term memory** is what is kept from the current episode or session (the conversation so far, or a compressed version of it); **long-term memory** is what the agent keeps across episodes or sessions, in an external store, and retrieves when it is relevant.

## Intuition

> [!intuition] The model remembers only what you send it
> An LLM has no memory between calls: each call sees only the messages sent with it. An agent "remembers" because the code around the model decides what goes back into the prompt each time. Memory is engineered.

**Four kinds of memory**, borrowed from human cognition:

| Kind | What it is | In an LLM agent |
|---|---|---|
| Working | held while in use | chat history fed back to the LLM |
| Episodic | personally experienced events | log of actions and outcomes |
| Semantic | general facts and meanings | external database, or the weights |
| Procedural | how to perform skills | the weights, or stored experiences (debugging lessons, Auto Memory) |

## Key Properties / Variants

**Short-term memory and its problems.** The simplest version appends every message to the next prompt. The history can then exceed the context window, and even when it fits there is **context rot**: as the number of tokens in the context grows, the model's ability to accurately recall information from it decreases. Four strategies manage it:

- **Truncation:** cut everything beyond a token limit. Simple and bounded; loses information indiscriminately and can drop critical instructions such as the system prompt.
- **Trimming:** selectively remove content judged less useful, for example keep the system prompt plus the last N turns. Keeps the instructions, but needs a decision on what is relevant, and relevant older facts can still go. Some sources use the word interchangeably with truncation.
- **Summarisation:** ask the LLM to summarise the history. Compact, handles long histories; loses details and can introduce errors.
- **Note-taking:** extract key facts, decisions, progress and constraints into structured notes, written by code or by the agent. Preserves what matters and supports retrieval; needs maintenance and human effort to decide relevance.

**Long-term memory** saves information to an external store and retrieves it later. It gives continuity across sessions, holds more than the context can, and can be updated without retraining the model. But retrieved memories can be outdated or used in the wrong context, and retrieval can fail. Retrieval from an external store is the idea behind [[Retrieval-Augmented Generation]].

**Context engineering** is "the art and science of curating what will go into the limited context window from that constantly evolving universe of possible information" (Anthropic): finding the smallest set of high-signal tokens that maximise the likelihood of the desired outcome. Claude Code's techniques: compaction (summarising a long conversation), structured note-taking stored outside the context, and persistent Markdown memory files (Auto Memory).

> [!example] Lab 3's Coin House
> Short-term: the agent sees one room at a time, so it must remember doors and coins; one strategy keeps notes written by code (doors per room, rooms visited, coins seen). Long-term: each day it stores the door map, the rooms where coins appeared and an LLM-written lesson (the four-type list files stored lessons as procedural, Lecture 8's own example; Lab 3 calls its lesson episodic), and the next day it retrieves the most similar records of that house to go straight to the right rooms. After a renovation those memories are outdated.

## Connections

- Part of the [[Agent Harness]] around an [[LLM Agent]]
- Observations in the [[ReAct]] loop add to short-term memory
- Long-term retrieval: [[Retrieval-Augmented Generation]], [[Agentic Search]]
- [[Partial Observability]] (as in the Coin House) makes memory matter more
- Tool results also enter the context: [[Tool Calling]]

## Appears In

- [[AGAI-L08 - Tools, Memory and Planning]]
- [[AGAI-L12 - Agentic Societies]] (memory stream with retrieval in Generative Agents; components in Concordia)
