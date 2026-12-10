---
type: concept
aliases: [DeepSeek-R1, DeepSeek R1]
course: [IR, RL, AGAI]
tags: [llm, reasoning, reinforcement-learning, emergent-behavior]
status: complete
---

# DeepSeek-R1

> [!definition] DeepSeek-R1
> A reasoning LLM trained mainly with reinforcement learning on tasks with checkable answers. The paper's pure-RL model, **DeepSeek-R1-Zero**, starts from a base model with no supervised fine-tuning and learns chain-of-thought reasoning from outcome rewards alone. The released **DeepSeek-R1** wraps that RL in a four-stage pipeline: cold-start SFT on a few thousand examples (readable reasoning format), reasoning RL (with an added language-consistency reward), rejection-sampling SFT on about 800k samples including general non-reasoning data, and a final RL stage for helpfulness and safety.

## Key Breakthrough

**RL without demonstrations**: Unlike prior work that required SFT on human-written reasoning traces, DeepSeek-R1-Zero shows that reasoning behaviors can **emerge** from RL training alone. Its outputs were hard to read (mixed languages, poor formatting), which is why the released DeepSeek-R1 adds the SFT and alignment stages around the reasoning RL.

## Emergent Behaviors

When trained with only rule-based outcome rewards (final-answer accuracy plus format):

1. **Extended thinking**: Model produces longer reasoning chains
2. **Self-verification**: "Let me check this calculation..."
3. **Backtracking**: Recognizing and correcting errors mid-reasoning
4. **Multi-step decomposition**: Breaking complex problems into parts

> [!intuition] **Why This Works**
> The reward signal creates selection pressure: trajectories with correct answers are reinforced. The model "discovers" that certain patterns (checking work, step-by-step reasoning) correlate with higher accuracy, so these behaviors are learned.

## Training Details

| Component | Choice |
|-----------|--------|
| **Base model** | DeepSeek-V3 base (pre-trained) |
| **RL formulation** | Policy = the LLM; state = question plus tokens so far; action = next token (a complete answer is an episode); sparse reward at the end |
| **Algorithm** | [[GRPO]]: each answer judged against others sampled for the same question, no critic |
| **Reward (reasoning RL)** | Rule-based: accuracy (final answer matches the reference, code passes tests) plus format (reasoning inside `<think>` tags). No neural reward model for reasoning, neither outcome nor process (per-step), since large-scale RL tends to exploit one ([[Reward Hacking]]) and retraining it is costly |
| **Demonstrations** | None for R1-Zero; R1 adds a small cold-start SFT set and a large rejection-sampled SFT set |

## Significance

1. **Scalable**: No need to collect expensive reasoning demonstrations
2. **Generalizable**: Reasoning transfers across domains
3. **Foundation for agentic systems**: Extended to [[SEARCH-R1]] with retrieval

## Connection to System 2 Thinking

DeepSeek-R1 exhibits "System 2" cognitive behavior:
- Slow, deliberate processing
- Explicit reasoning steps
- Self-monitoring and correction

This contrasts with "System 1" (fast, pattern-matching) typical of standard LLM inference.

## Appears In

- [[IR-L13 - RL for Reasoning and Search]]
- DeepSeek-AI, "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning" (2025)
- [[AGAI-L01 - Agents, Multiagent Systems and Agentic AI]] (reasoning LLMs)
- [[AGAI-L07b - Reasoning in LLMs]] (RL for reasoning, the RL formulation of text generation)
- [[AGAI-L09 - Agentic Retrieval]] (R1-Zero and the four-stage R1 pipeline, SEARCH-R1)
- [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems]]
- [[AGAI-Paper - ReAct]]
- [[AGAI-Paper - Reflexion]]
