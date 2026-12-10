---
type: concept
aliases: [tool calling, function calling, native tool calling, tool use]
course: [AGAI]
tags: [agents, llm, tools]
status: complete
---

# Tool Calling

## Definition

> [!definition] Tool and tool calling
> A **tool** is a function that an AI agent can call, such as web search, a calculator, a code interpreter or a database operation. **Tool calling** (function calling) is the mechanism by which an LLM emits a structured request to call a tool, which the application parses and executes before feeding the result back to the model.

## Intuition

> [!intuition] The model can only say what it wants done
> An LLM only produces text. It can express the *intent* to use a tool ("call get_weather with location Paris") but cannot run anything. Reasoning lets an agent think and plan; tools let it act, but only because code written by people turns that intent into an actual function call and turns the result back into text.

Making a tool usable takes five steps:

1. **Tool creation:** implement and document the tool so an LLM can use it. The model never sees the code: name, description and argument descriptions are its whole interface.
2. **Tool definition:** make the agent aware of the tool, in one of three ways: describe it in the system prompt (the old way); pass a JSON schema to the API as a separate `tools=...` argument (native tool calling); or let the agent discover tools through a standard protocol such as [[Model Context Protocol (MCP)|MCP]].
3. **Tool selection and learning:** the model picks a tool and arguments, by inferring from names and descriptions, or after training for it, as in [[Toolformer]].
4. **Tool calling:** parse the call and execute the function.
5. **Tool output processing:** feed the result back into the LLM as a message.

## Key Properties / Variants

**A native tool definition** (JSON schema):

```json
{"type": "function", "name": "get_horoscope",
 "description": "Get today's horoscope (...)",
 "parameters": {"type": "object",
   "properties": {"sign": {"type": "string", "description": "An astrological sign (...)"}}}}
```

**The model's output**, a structured tool-call object (from a separate weather example); the arguments are a JSON string the application must parse:

```json
"tool_calls": [{"id": "call_123", "type": "function",
  "function": {"name": "get_weather", "arguments": "{\"location\":\"Amsterdam\"}"}}]
```

**Executing it** (Lab 3): `str(tools[tool_name](**arguments))`, where `tools` maps names to function objects, `**arguments` passes the parsed arguments as keywords, and `str` turns the result into text.

**The tool calling flow:**
1. Request to the model with the tools it could call.
2. Receive a tool call from the model.
3. Execute code on the application side with input from the call.
4. Second request to the model with the tool output (and all prior messages).
5. Final response from the model, or more tool calls.

**The native tool-calling loop**, in more detail:
- The application executes its own functions; the model provider only returns the call.
- `tool_calls` is a list: one response can request several calls, each with its own `id`.
- Each result goes back as a message with role `tool` and the `tool_call_id` of the call it answers, after the assistant message holding the calls; never as a new system prompt.
- The tool schemas are sent with every request, because the model keeps nothing between requests.
- The loop ends when the model answers without a tool call (the final answer), or when a step limit is reached.

**Prompt-based against native calling.** With tools described in the prompt, the model writes free text that may contain no valid JSON, a non-existent tool or a missing argument; the application must find, parse and validate the call. Native calling moves the format into the API, so the call comes back structured. Either way, a good harness returns errors to the model as the tool result so it can correct itself.

**Good tool documentation** has a descriptive name, says what the tool does and does not do, describes each argument with valid values, states what it returns including the failure case, and returns informative errors.

## Connections

- The action step of the [[ReAct]] loop and of an [[LLM Agent]]
- Learned by fine-tuning in [[Toolformer]]
- Standardised across applications by [[Model Context Protocol (MCP)]]
- Part of the [[Agent Harness]] around the model
- Tool outputs fill the context, so they interact with [[Agent Memory]]

## Appears In

- [[AGAI-L08 - Tools, Memory and Planning]]
