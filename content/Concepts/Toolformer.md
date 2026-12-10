---
type: concept
aliases: [Toolformer (Schick et al.)]
course: [AGAI]
tags: [agents, llm, tools]
status: complete
---

# Toolformer

## Definition

> [!definition] Toolformer (Schick et al., NeurIPS 2023)
> A method by which a language model **teaches itself to use tools** (APIs such as a calculator or a search engine). The model samples candidate tool calls in ordinary text, executes them, keeps only the calls whose results make the following text easier to predict, and is fine-tuned on the text with those calls inserted. The training data is **self-supervised**: no human labels which calls are useful.

## Intuition

> [!intuition] A call is useful if it helps you guess what comes next
> Imagine reading "The Eiffel Tower is 330 metres tall, so 40 copies stacked would reach ..." and being allowed to pause and use a calculator. If the calculator's answer makes the next words easy to predict, the pause was worth it. Toolformer turns this into a training signal: it tries tool calls all over a text corpus and keeps exactly the ones whose results help predict the text that follows. Then it trains on those examples, so the model learns *when* a tool helps and *how* to call it.

An LLM can select tools in two ways: infer from each tool's name and description at run time (as in native [[Tool Calling|tool calling]]), or be trained to be good at tool use. Toolformer is an influential example of the second.

## Mathematical Formulation

The four steps:

1. **Sample API calls.** Prompt the language model itself with a few examples of how to use each tool; let it propose candidate calls at positions in existing text where it thinks a call fits. (From the paper: positions are those where the model gives the start-of-call token a probability above a threshold.)
2. **Execute API calls.** Run each candidate with the real tool and collect the result.
3. **Filter API calls.** Keep a call only if its result lowers the model's loss on the following text.
4. **Fine-tune.** Insert the kept calls and results into the text, building a self-supervised dataset, and fine-tune the model on it with the standard language-modelling objective. There is no reinforcement learning and no task reward.

The filter (from the paper, beyond what the lecture states): for a call $c_i$ at position $i$ with result $r_i$, define the weighted loss on the tokens after $i$,

$$L_i(z) = -\sum_{j=i}^{n} w_{j-i} \log p_M(x_j \mid z, x_{1:j-1})$$

where:
- $x_1, \dots, x_n$ is the text
- $z$ is a prefix given to the model (a tool call, possibly with its result, or nothing)
- $p_M$ is the model's next-token probability
- $w_{j-i}$ are weights that decrease with distance, so the call is judged on the tokens near it

Compare $L_i^+ = L_i(\text{call } c_i \text{ with result } r_i)$ against $L_i^- = \min\big(L_i(\text{no call}),\ L_i(\text{call } c_i \text{ without result})\big)$, and keep the call if

$$L_i^- - L_i^+ \ge \tau_f$$

with $\tau_f$ a threshold. Taking the minimum in $L_i^-$ checks that it is the *result* that helps, beyond the mere text of the call.

## Key Properties / Variants

- **Self-supervised:** no human labels which calls are useful; the text decides. (From the paper, beyond the lecture: only a handful of human-written examples per tool are needed for sampling.)
- From the paper, beyond the lecture: **the model decides when to call:** after fine-tuning, it emits a call mid-generation; decoding pauses, the tool runs, the result is inserted, and generation continues.
- From the paper, beyond the lecture: **language modelling is preserved:** the fine-tuning data is the original text plus calls, so the model stays a general language model.
- Background beyond the course material: the paper used GPT-J with a calculator, a question-answering system, Wikipedia search, a machine translator and a calendar.
- From the paper (on the final's reading list): **findings.** Clearly better zero-shot results on downstream tasks, often competitive with much larger models such as GPT-3; perplexity on ordinary text not hurt; the benefit of tools appears only from a certain model size, smaller models doing about as well with or without them.
- From the paper: **limitations.** No chaining of tools (each tool's calls are sampled independently, so the data has no chains); no interactive use such as browsing search results; sensitive to the exact wording of the input; sample-inefficient; ignores the cost of a call.

## Connections

- Solves the tool selection and learning step of [[Tool Calling]]
- Trains [[Large Language Models (LLM)]] by fine-tuning, compare [[Supervised Fine-Tuning (SFT)]]
- Alternative to choosing tools purely in context, as in [[ReAct]] prompting
- Part of building an [[LLM Agent]]

## Appears In

- [[AGAI-L08 - Tools, Memory and Planning]]
