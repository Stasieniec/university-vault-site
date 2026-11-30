---
type: concept
aliases: [ToT, tree of thought, tree-of-thoughts]
course: [AGAI]
tags: [llm, prompting, reasoning, search, test-time-compute]
status: complete
---

# Tree of Thoughts

## Definition

> [!definition] Tree of thoughts (Yao et al., NeurIPS 2023)
> An inference-time method that **explores the reasoning paths directly** and **evaluates intermediate steps**. From each partial solution the LLM **generates several possible next steps** (thoughts), the LLM also **evaluates** these alternatives, the most **promising branches are selected** and expanded, and the search **backtracks** when a branch does not lead to a solution.

## Intuition

> [!intuition] Deliberate search instead of one pass
> Chain-of-thought commits to each step as soon as it writes it; one bad step early ruins the rest. [[Self-Consistency]] runs several chains but still judges only the finished answers. Tree of thoughts treats reasoning as a search problem: at every step it considers alternatives, judges which partial solutions look promising, and drops the rest before wasting tokens on them. It is the LLM version of thinking a few moves ahead in a game.

> [!example] Similar to guided MCTS
> AlphaGo's [[Monte Carlo Tree Search (MCTS)|Monte Carlo tree search]] uses a policy network to propose promising moves and a value network to score new positions. In tree of thoughts, the LLM as **generator** plays the policy network (proposing next thoughts) and the LLM as **evaluator** plays the value network (scoring partial solutions).

## Mathematical Formulation

Compared with other prompting styles: IO prompting (plain input-output prompting) maps the input straight to the output; chain-of-thought writes one chain; self-consistency (CoT-SC) runs several chains and votes at the end; tree of thoughts branches at every step, scores the partial chains, prunes the bad ones and follows the good ones to the output.

```pseudo
Algorithm: Tree of thoughts, breadth-first (sketch)
───────────────────────────────────────────────────
Input: question x, LLM, steps T, proposals per state k, beam width b
frontier ← { x }                                   // partial solutions
for t = 1 .. T:
    candidates ← {}
    for each state s in frontier:
        add k next thoughts proposed by the LLM from s to candidates   // generate
    v(c) ← LLM-as-evaluator score of c, for every candidate c          // evaluate
    frontier ← the b candidates with the highest v                     // select, prune
return the best complete solution in frontier
```

A depth-first version expands the best thought first and backtracks when the evaluator judges a state a dead end.

LLM calls for breadth-first search (one call per proposal and per evaluation):

$$\text{calls} \approx T \cdot (b k + b k) = 2bkT$$

where:
- $T$ is the number of reasoning steps (depth)
- $b$ is the number of states kept per step (breadth); the first step starts from the question alone, so it has one state
- $k$ is the number of next thoughts proposed per state

The first step therefore costs less ($k$ proposals). One propose call can return several thoughts at once, which lowers the count; evaluation may sample the evaluator several times per state, and backtracking in depth-first search adds calls, which raise it.

## Key Properties / Variants

- **Evaluates partial solutions**, which neither chain-of-thought nor self-consistency does.
- **The same LLM** proposes and evaluates; no trained verifier is needed. Outside the course material: Yao et al. evaluate either by scoring each state (for example "sure / likely / impossible") or by asking the LLM to vote for the most promising state.
- **Most expensive** of the common prompting techniques in LLM calls; the cost depends on the search breadth, depth and backtracking. It is a form of [[Test-Time Compute Scaling]] spent on search.
- **Search algorithms:** breadth-first search keeps the best $b$ states per level (like [[Beam Search|beam search]] over thoughts); depth-first search follows one branch and backtracks. Later work uses MCTS (outside the course material).
- **System 2.** A plain LLM generates the next token without search ("System 1"); tree of thoughts adds explicit search over its own thoughts.
- Outside the course material: on the Game of 24 puzzle (combine four numbers with arithmetic to make 24), Yao et al. report tree of thoughts solving far more puzzles than chain-of-thought or self-consistency with GPT-4.

## Connections

- Extends: [[Chain-of-Thought Prompting]], [[Self-Consistency]]
- Similar to: [[Monte Carlo Tree Search (MCTS)]], [[Beam Search]]
- Instance of: [[Test-Time Compute Scaling]]
- Compared with: [[Self-Refine]]

## Appears In

- [[AGAI-L07b - Reasoning in LLMs]]
