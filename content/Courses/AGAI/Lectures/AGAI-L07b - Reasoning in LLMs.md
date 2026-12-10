---
type: lecture
course: 5204AGAI6Y
week: 4
lecture: 7
date: 2026-11-17
book_sections: []
topics:
  - "[[Chain-of-Thought Prompting]]"
  - "[[Autoregressive Generation]]"
  - "[[In-Context Learning]]"
  - "[[Scaling Laws]]"
  - "[[Test-Time Compute Scaling]]"
  - "[[Self-Refine]]"
  - "[[Self-Consistency]]"
  - "[[Tree of Thoughts]]"
  - "[[Supervised Fine-Tuning (SFT)]]"
  - "[[DeepSeek-R1]]"
  - "[[GRPO]]"
status: complete
---

# AGAI-L07b: Reasoning in LLMs

> [!abstract] In short
> An LLM reasons when it writes thoughts or steps before its final answer: more tokens buy a better answer. It helps because the model writes one token at a time: every step it writes stays in the context, so each next token becomes a small, local step. With the weights frozen, reasoning is added by prompting for one chain (few-shot or zero-shot chain-of-thought, plan-and-solve), by letting the model critique and revise its own answer (Self-Refine), by sampling several chains and choosing one (self-consistency, best-of-N), or by searching over steps (Tree of Thoughts). Chain-of-thought and plan-and-solve need one LLM call per question; the others need several. Reasoning can also be trained in, by fine-tuning on reasoning examples or with reinforcement learning, as in DeepSeek-R1: the LLM is a policy over tokens, rewarded by rules for a correct final answer and the right format, and trained with GRPO, which needs no critic.
>
> On the final: three multiple-choice questions and one open question on reasoning, drawing on this lecture, Labs 3 and 4, and the papers on chain-of-thought (Wei et al.), Self-Refine (Madaan et al.) and Tree of Thoughts (Yao et al.). The mock asked which technique a prompt is, which techniques need one call, DeepSeek-R1's RL, and an open question on route planning in Lab 3's house.

## What reasoning means for an LLM

An LLM reasons when it **generates thoughts (or steps) before reaching the final answer**. Take this question:

> A bat and a ball cost €1.10 together. The bat costs €1 more than the ball. How much does the ball cost?

A **direct answer** gives only the result ("The ball costs €0.05"). An **answer with reasoning** writes the working first: let $x$ be the ball's price, so $x + (x + 1) = 1.10$, $2x = 0.10$, $x = €0.05$. Reasoning costs **more tokens** and buys a **higher-quality response**.

[[AGAI-L06a - From Deep MARL to Reasoning#From RL to agentic AI|Lecture 6a]] named two modes of thinking: **System 1**, fast and intuitive, and **System 2**, slow and deliberate (such as search). A plain LLM is System 1, producing the next token without deliberation. The methods below add something closer to System 2.

## Why writing the reasoning first helps

An LLM is **[[Autoregressive Generation|autoregressive]]**: it generates one token at a time, each predicted from the prompt plus the tokens written so far. Every token gets the same fixed amount of computation, and nothing carries over from one token to the next except what is written in the context.

Lab 3 tested this on the **Coin House**: a house of nine rooms on a 3 by 3 grid, with some doors between neighbouring rooms missing. The model reads the whole house once and must end its answer with a plan, such as `PLAN: go east; go south; take red coin`, which is then executed without feedback (open-loop planning). Plans asked for directly often fail, for example by walking through a door that does not exist. Prompting techniques that make the model write intermediate steps (chain-of-thought, plan-and-solve, few-shot examples with reasoning) improved its plans.

The reason: whether the third move is possible depends on where the first two led, and with a direct plan that position is written nowhere. With reasoning, the model writes "I am in the kitchen. Its doors lead west (hallway) and south (living room). I go south." That state is now in the context, and the next step only has to read it.

> [!definition] Why reasoning before the answer helps an autoregressive LLM
> If the model must write the plan at once, it must keep track of the room, its doors and the route without writing them down. When it writes the intermediate state (the room it is in, the doors of that room, the door it takes), that state is in the context, and **each next token becomes an easy, local step**.

More tokens also means more computation in total. The flip side: a wrong step that is written down is trusted by everything after it.

## Scaling laws hit diminishing returns

**[[Scaling Laws]]** (Kaplan et al.) study how increasing **model size**, **training data** and **computational resources** affects model performance. The loss falls as a **power law** in each, so bigger models, more data and more compute give **predictable improvements**, but with **diminishing marginal returns**: each further gain needs a multiple of the resources of the previous one.

Ever larger models become very expensive. Hence the question: **could we get more performance by allocating some compute to inference?**

### Signs that inference-time compute helps

- **[[In-Context Learning|In-context learning]]** (shown with GPT-3): a sufficiently large LLM learns a new task just from instructions or a **few** examples in its input, with no change to its weights.
- **Scaling laws hold at inference time too** ([[Test-Time Compute Scaling]], Snell et al.): giving an LLM **additional computation at test time** yields better responses, and spending it well can be more effective than scaling model parameters.

### Train-time and test-time compute

- **Train-time compute:** a better *model*, through more or better training.
- **Test-time compute** (inference-time compute): a better *answer* from the same weights, through more computation when the question is asked: thinking longer, sampling more, searching.

Reasoning models use both. OpenAI reports that **o1** improves with more RL (train-time) and with more thinking time (test-time). The **[[DeepSeek-R1]]** authors write that the key to unlocking reasoning is **hard reasoning questions, a reliable verifier and sufficient computational resources for RL**, and that behaviours such as **self-verification and reflection** seemed to **emerge organically** during RL.

## How to enable or improve reasoning

Methods act either at **inference time**, with the weights frozen, or at **training time**, by changing the weights. Inference-time methods are compared by their cost in **LLM calls**: one call is one request to the model and one response. A technique needs **one call** when a single prompt produces the whole answer, reasoning included. It needs **several** when it loops (critique, then revise), samples several answers, or searches.

## Inference time: prompting a single chain

### Few-shot chain-of-thought

**[[Chain-of-Thought Prompting|Chain-of-thought (CoT) prompting]]** (Wei et al.) adds a **few demonstrations of reasoning steps** to the prompt. The model imitates the format, writes its own steps for the new question, and solves more multi-step problems.

> [!example] Few-shot CoT
> The prompt holds one solved question with its working ("Roger started with 5 balls. 2 cans of 3 tennis balls each is 6 tennis balls. 5 + 6 = 11. The answer is 11."), then the new question about 23 apples, 20 used and 6 bought. The model answers in the same style: "23 - 20 = 3 ... 3 + 6 = 9. The answer is 9."

Plain **few-shot** prompting gives solved examples without their reasoning (question and answer only); few-shot CoT adds the worked steps. In Lab 3, the demonstrations were two solved houses whose answers name, at every step, the room the agent is in and its doors, then give the PLAN line.

What Wei et al. found:

- **Prompting alone** is enough: no fine-tuning, no change to the weights.
- It improves **arithmetic, commonsense and symbolic reasoning** tasks, maths word problems among them.
- The ability **emerges with model scale**: the gains appear in sufficiently large models, and small models gain little or nothing.

**LLM calls: 1.** The cost is a longer prompt and the human effort of writing good demonstrations.

### Zero-shot chain-of-thought

Kojima et al. found that LLMs do significantly better on reasoning tasks simply by adding **"Let's think step by step."**, with **no examples**. A prompt with that sentence and no worked examples is zero-shot CoT; add worked examples and it becomes few-shot CoT. Two stages:

1. **Generate the reasoning:** the question followed by "Let's think step by step."
2. **Extract the final answer:** "The answer is", so the answer comes out in a form that can be read off.

**LLM calls: 1** when one prompt asks for the reasoning and then the answer on a fixed last line, as in Lab 3. Run as two separate requests, as Kojima et al. do, it is 2.

### Plan-and-solve

The limitation of zero-shot CoT: asking to think step by step **does not guarantee that the model organises its reasoning correctly**. Its errors are **calculation errors**, **skipped steps** and **misunderstanding** the problem.

> [!definition] Plan-and-solve (Wang et al.)
> Plan-and-solve first asks the model to **understand the problem and devise a plan** (split the task into subtasks), and then to **carry out the plan step by step**, in the **same single call**. It addresses errors of zero-shot chain-of-thought such as **skipped steps, calculation errors and misunderstanding the problem**.

Lab 3's plan-and-solve prompt for the Coin House: first, understand the problem (which room are you in, which room holds your coin); second, devise a plan (list the rooms you will pass through, from start to goal); third, carry out the plan step by step, checking for every move that the door exists; finally, write the PLAN line.

The plan lists every subtask up front, so the model is less likely to skip one. Wang et al. aim the plan at skipped steps, and an extended version (PS+), with more detailed instructions, at calculation errors.

**LLM calls: 1.**

### Self-refine

> [!definition] Self-Refine (Madaan et al.)
> A prompting technique in which **one large language model improves its own output in a loop**. It writes a draft, critiques the draft, and then revises it.

The loop:

1. Generate an initial answer.
2. Ask the LLM for **feedback** on the answer.
3. Ask the LLM to **improve** the answer using that feedback.
4. Repeat steps 2 and 3 until a **stopping condition** (a fixed number of rounds, or feedback that finds nothing left to fix).

What Madaan et al. show:

- A **single LLM** is generator, feedback provider and refiner, with different prompts.
- It needs **no supervised training data, no additional training and no reinforcement learning**, and no external reward or second model.
- Across diverse tasks, from dialogue responses to maths reasoning, its outputs were **preferred over one-step generation by the same model**, and even GPT-4 improved at test time.

**LLM calls: several**, $1 + 2R$ for $R$ rounds with separate feedback and refinement calls; if the loop stops on the feedback, the number is not known in advance. Lab 3's version makes 2: a CoT answer, then one call that checks the plan move by move against the doors and corrects it.

Its weakness: the critic is the same model, with the same blind spots as the writer. [[Reflexion]] ([[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems|Lecture 10]]) carries the same idea across attempts, with feedback from the environment.

## Inference time: many chains, then choose

### Self-consistency

The idea: **if several different reasoning paths independently arrive at the same answer, that answer is more likely to be correct.** **[[Self-Consistency]]** (Wang et al.):

1. **Sample** multiple CoT answers, with randomness so the paths differ (identical chains would only repeat one mistake).
2. **Aggregate** them by final answer, ignoring how each got there.
3. **Return the most common answer** (majority vote).

> [!example] Self-consistency on the bat and ball
> Five sampled chains end in €0.05, €0.10, €0.05, €0.05, €0.10. The vote returns €0.05, three to two. A single CoT call could just as well have returned one of the wrong chains.

**LLM calls: K**, one per sampled path; the vote is ordinary code. It needs final answers that can be compared for equality (a number, a choice, a plan), so it suits maths and planning better than free-form text.

### Best-of-N

Best-of-N starts the same way, **generating multiple alternatives**, but **evaluates the alternatives and chooses the best one**:

1. **Sample** $N$ reasoning processes.
2. **Score** each with a **reward model** (a **verifier**).
3. **Choose** the best answer by score.

**LLM calls: N** generations plus **N verifier evaluations**. The result is capped by the verifier's quality. In exchange, a verifier can pick a correct minority answer that a majority vote would discard.

## Inference time: search over thoughts

### Tree of thoughts

Self-consistency and best-of-N judge only **finished** answers. **[[Tree of Thoughts]]** (Yao et al.) **explores the reasoning paths directly** and **evaluates intermediate steps**: the LLM generates **several possible next steps** (thoughts), **evaluates these alternatives** (the evaluator is also the LLM), **selects promising branches**, and can **backtrack** if a branch does not lead to a solution.

Yao et al.'s starting point: a model writing left to right commits to each token, so it cannot explore alternatives, look ahead or go back, which fails on tasks where early choices matter. Their framework has four parts:

- **Thoughts:** the problem is split into intermediate steps, each a coherent piece of text (one equation line, a few words, a writing plan).
- **Thought generator:** the LLM samples several thoughts independently, or proposes several in one prompt.
- **State evaluator:** the LLM judges partial solutions, either by **valuing** each one (for example sure, likely or impossible) or by **voting** for the most promising.
- **Search algorithm:** **breadth-first search** keeps the few most promising states at each step; **depth-first search** follows the most promising first and backtracks from dead ends.

No training and no extra model are needed: a pre-trained LLM generates and evaluates. On three tasks that need planning or search (the Game of 24, creative writing, mini crosswords), Tree of Thoughts did clearly better than chain-of-thought. On the Game of 24 the gap was largest: chain-of-thought often went wrong already at the first step.

Set against the other styles: **IO prompting** (plain input-output prompting) maps the input straight to the output; **CoT** writes one chain; **self-consistency (CoT-SC)** runs several chains independently and votes at the end; **tree of thoughts** branches at every step, scores the partial chains, prunes the bad ones and follows the good ones.

It resembles AlphaGo's guided [[Monte Carlo Tree Search (MCTS)|MCTS]] ([[AGAI-L06a - From Deep MARL to Reasoning#AlphaGo: search guided by two networks|Lecture 6a]]): the LLM as generator plays the policy network (proposing moves), the LLM as evaluator the value network (scoring positions).

**LLM calls: many:** generation and evaluation calls for every step of the search, more with backtracking.

### The inference-time methods compared

| Method | Picks the answer by | LLM calls |
|---|---|---|
| Few-shot CoT | the one chain | 1 |
| Zero-shot CoT | the one chain | 1 (2 if split) |
| Plan-and-solve | the one chain | 1 |
| Self-refine | last revision | $1 + 2R$ |
| Self-consistency | majority vote | $K$ |
| Best-of-N | verifier score | $N$ + $N$ scores |
| Tree of thoughts | search | many |

Lab 3 compared these on the Coin House and asked for a technique of your own within at most 3 LLM calls per task. [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems|ReAct]] (Lab 4) keeps the reasoning but lets observations change the next step, which an open-loop plan cannot.

## Training time: changing the weights

### Supervised fine-tuning on reasoning examples

**[[Supervised Fine-Tuning (SFT)]]** for reasoning changes the model's parameters using **high-quality reasoning examples with step-by-step explanations**. The examples come from:

- **Human-annotated data**, which is costly.
- **Larger LLMs.** In "reasoning teachers" (Ho et al.), a **large teacher** is prompted with **zero-shot CoT** on a set of questions, its **reasoning samples** are collected, and a **small student** is fine-tuned on them.

```mermaid
flowchart LR
  Q[questions] -->|prompt| T[large teacher]
  T -->|zero-shot CoT| R[reasoning samples]
  R -->|fine-tuning| S[small student]
```

### Reinforcement learning

Instead of giving training examples, **let the model generate solutions, evaluate their quality with a reward system, and optimise the model to produce better solutions.** This is how o1 and DeepSeek-R1 were trained.

**DeepSeek-R1** incentivises the model to **discover** effective reasoning strategies through [[Reinforcement Learning|RL]]. Generation is framed as a **finite-horizon, episodic [[Markov Decision Process|MDP]] with sparse rewards**:

> [!definition] DeepSeek-R1's RL formulation
> The **policy is the language model itself**, $\pi_\theta(a_t \mid s_t)$, where:
> - $\theta$: the LLM's parameters
> - $s_t$: the original question plus the tokens generated so far
> - $a_t$: the next token (the **action space is the token vocabulary**)
> - **reward**: **accuracy + format**

Reading the pieces:

- **Actions are tokens.** A complete answer is one episode of many actions, ending at the end-of-sequence token or a length limit (finite horizon). The next state is the current one with the chosen token appended.
- **The reward is rule-based** and comes once the response is finished (sparse). **Accuracy** checks the final answer against the correct one, by a rule (for example a maths answer in a fixed format). **Format** checks that the reasoning is written inside the required tags (`<think>` and `</think>`).
- **No neural reward model for reasoning.** For reasoning tasks, DeepSeek-R1 uses no learned model to score answers, and no process reward model to score each intermediate reasoning step: in large-scale RL the policy learns to exploit a learned reward model ([[Reward Hacking|reward hacking]]), and retraining one costs a lot of compute.

The weights are adjusted with a [[Policy Gradient Methods|policy gradient]] method, which makes high-reward responses more likely. Such methods compare each response's reward with a **baseline**, the reward it was expected to get, and push up what beats it and down what falls short.

> [!definition] GRPO (Group Relative Policy Optimization)
> Similar to [[PPO]], but **without the critic**, which saves computation. A **critic** is a second network, as large as the LLM, trained to predict the expected reward from a state; PPO uses it as the baseline. Instead, [[GRPO]] **estimates the relative quality of a solution by comparing it with other solutions generated for the same question.**

> [!example] One GRPO group
> Four sampled answers to one maths question get rewards 1, 0, 0, 1. The group's average is 0.5, so the two correct answers beat it and are reinforced token by token, and the two wrong ones are pushed down. If all four had been correct, nothing would stand out and nothing would change: a question the model always gets right teaches it nothing.

In the RL-only version, **DeepSeek-R1-Zero**, nobody shows the model how to reason; only the final answer's accuracy and the format are rewarded. Behaviours that raise the chance of a correct answer, such as checking its own work and reconsidering a step, get reinforced. That is how self-verification and reflection "emerged organically".

## What is still hard

- **Reliability:** getting the correct answer **systematically**, and not only on a good sample.
- **Sensitivity to the prompt:** small wording changes still change results; prompting is "still magic".
- **Better rewards:** collecting high-quality rewards is hard, **especially at intermediate steps**. An outcome reward says only whether the final answer was right, not which step went wrong.
- **Verbosity:** reasoning models are sometimes too verbose; answer quality must be balanced against the number of tokens.

## What to be able to answer

- What reasoning in an LLM is, its cost, and why writing the steps first helps an autoregressive model.
- Which technique a prompt is (zero-shot or few-shot CoT, plan-and-solve), and which techniques need one LLM call against several.
- Plan-and-solve and the zero-shot CoT errors it addresses; Self-Refine's loop and what it does not need.
- Self-consistency against best-of-N against tree of thoughts; Tree of Thoughts' generator, evaluator and search.
- The headline findings of Wei et al., Madaan et al. and Yao et al.
- Train-time against test-time compute; reasoning teachers.
- DeepSeek-R1's RL: policy, state, action, rule-based reward, no neural reward model, GRPO without a critic.

Full model answers are in the exam questions below.

## Exam questions

> [!exam]- Mock final Q1: "Let's think step by step", no worked examples: which technique?
> A prompt adds "Let's think step by step" to a question, and gives no worked examples. Which technique is this? (A) Zero-shot chain-of-thought (B) Few-shot chain-of-thought (C) Self-consistency (D) Plan-and-solve
>
> **Key points:** A.
>
> **A, zero-shot chain-of-thought.** (B) Few-shot CoT puts worked examples with their reasoning in the prompt; here there are none. (C) Self-consistency samples several answers and takes a majority vote; this is one prompt. (D) Plan-and-solve asks the model to understand the problem and devise a plan before carrying it out; "step by step" alone does not ask for a plan.

> [!exam]- Mock final Q2: which techniques need only one LLM call per question? Select all.
> Which techniques need only one LLM call per question? Select all. (A) Plan-and-solve (B) Self-Refine (C) Few-shot chain-of-thought (D) Tree of Thoughts (E) Self-consistency with K = 5 sampled answers
>
> **Key points:** A and C.
>
> **A and C.** (A) Plan-and-solve plans and carries out the plan in the same single call. (B) Self-Refine needs at least a draft and a critique-and-revise call, $1 + 2R$ with separate calls. (C) Few-shot CoT is one prompt with demonstrations. (D) Tree of Thoughts makes generation and evaluation calls at every step of its search. (E) Self-consistency samples 5 answers, so 5 calls.

> [!exam]- Mock final Q3: which statements about DeepSeek-R1's RL training are correct?
> Which statements about the RL training of DeepSeek-R1 are correct? (A) The reward checks the accuracy of the final answer and the format of the output (the reasoning inside the required tags). (B) A neural reward model scores every intermediate reasoning step. (C) GRPO judges each sampled answer relative to other answers sampled for the same question, so no critic network is needed. (D) Each action of the policy is a complete answer, not a token.
>
> **Key points:** A and C.
>
> **A and C.** (A) The reward is rule-based: accuracy plus format. (B) False: for reasoning, DeepSeek-R1 uses no neural reward model, for outcomes or for steps, because RL would learn to exploit it (reward hacking). (C) GRPO's baseline comes from the group of answers to the same question. (D) False: each action is the next token; a complete answer is a whole episode.

> [!exam]- Mock final Q4: route through a house of nine rooms: CoT, plan-and-solve, Self-Refine
> An LLM must plan a route through a house of nine rooms connected by doors, and end its answer with a plan. Prompting the model directly gives few correct plans; zero-shot chain-of-thought gives many more. (a) Explain why asking the model to write its reasoning before the plan helps an autoregressive LLM. (2 points) (b) Describe plan-and-solve prompting. Which weakness of zero-shot chain-of-thought does it address? (2 points) (c) Describe Self-Refine. (2 points)
>
> **Key points:** without written steps the model must track room, doors and route internally; written intermediate state is in the context, so each next token is an easy, local step; plan-and-solve: understand the problem and devise a plan, then carry it out step by step, in one call; addresses skipped steps, calculation errors, misunderstanding; Self-Refine: one LLM drafts, critiques its draft, revises, in a loop.
>
> (a) If the model must write the plan at once, it must keep track of the room, its doors and the route without writing them down. When it writes the intermediate state (the room it is in, the doors of that room, the door it takes), that state is in the context, and each next token becomes an easy, local step.
>
> (b) Plan-and-solve first asks the model to understand the problem and devise a plan (for example, list the rooms, check each door), and then to carry out the plan step by step, in the same single call. It addresses errors of zero-shot chain-of-thought such as skipped steps, calculation errors and misunderstanding the problem.
>
> (c) Self-Refine is a prompting technique in which one large language model improves its own output in a loop. It writes a draft, critiques the draft, and then revises it. It needs no training, no extra model and no external reward.

> [!exam]- Open: maths questions, a call budget, with or without a verifier: which technique?
> A team answers maths word problems with an LLM and may spend up to 10 LLM calls per question. (a) They have no verifier. Describe a technique that uses the budget and explain why it helps. (2 points) (b) They now get a trained verifier. Which technique could they switch to, and when can it beat (a)? (2 points) (c) For a puzzle where an early wrong step dooms the rest, which technique fits better than both, and how does it work? (2 points)
>
> **Key points:** self-consistency: sample diverse CoT answers, majority vote over final answers; different correct paths converge, errors scatter; best-of-N: score each sample with the verifier, keep the best; can pick a correct minority answer, capped by the verifier; Tree of Thoughts evaluates partial solutions with the LLM, prunes, backtracks.
>
> (a) Self-consistency: sample up to 10 chain-of-thought answers with randomness so the paths differ, group them by final answer and return the most common one. If several different reasoning paths independently reach the same answer, it is more likely to be correct. Maths answers are numbers, so they can be compared for equality.
>
> (b) Best-of-N: sample the answers, score each with the verifier, and return the highest-scoring one. It can return a correct answer that only a minority of samples reached, which a majority vote would discard; its quality is capped by the verifier's, and the verifier costs extra evaluations.
>
> (c) Tree of Thoughts. Both (a) and (b) judge only finished answers. Tree of Thoughts lets the LLM propose several next steps, evaluates the partial solutions with the LLM itself (a value per state or a vote), keeps the promising ones (breadth-first or depth-first search) and backtracks from dead ends, so a bad early step is dropped before the rest is written. It needs many LLM calls.

> [!exam]- Open: DeepSeek-R1 as an RL problem, and SFT as the alternative
> (a) Formulate DeepSeek-R1's reasoning training as RL: policy, state, action, reward. (2 points) (b) How does GRPO set the baseline, and what does that save compared with PPO? (2 points) (c) Give the training-time alternative that uses reasoning examples, and where the examples can come from. (2 points)
>
> **Key points:** policy = the LLM; state = question plus tokens so far; action = next token; reward = rule-based accuracy + format, at the end; GRPO compares each answer with other answers to the same question, so no critic; SFT on step-by-step examples from humans (costly) or a large teacher's zero-shot CoT (reasoning teachers).
>
> (a) The policy is the language model itself, $\pi_\theta(a_t \mid s_t)$. The state is the original question plus the tokens generated so far; the action is the next token, so the action space is the vocabulary. The reward checks the accuracy of the final answer and the format (reasoning inside the required tags), by rules and only once the response is finished: a finite-horizon, episodic MDP with sparse rewards. No neural reward model is used for reasoning, because RL would learn to exploit it.
>
> (b) GRPO samples several answers to the same question and judges each by comparing its reward with the others'. Answers that beat the group are made more likely. PPO instead trains a critic, a second network as large as the LLM, to predict the expected reward; GRPO saves training and running it.
>
> (c) Supervised fine-tuning on high-quality reasoning examples with step-by-step explanations. Human-annotated examples are costly; larger LLMs can write them instead: in reasoning teachers, a large teacher answers questions with zero-shot CoT and a small student is fine-tuned on its reasoning samples.

> [!exam]- Which statements about chain-of-thought (Wei et al.) and Self-Refine are correct? Select all.
> Which statements about chain-of-thought prompting (Wei et al., 2022) and Self-Refine (Madaan et al., 2023) are correct? (A) Chain-of-thought prompting requires fine-tuning the model on reasoning traces. (B) The gains of chain-of-thought prompting appear in sufficiently large models. (C) Self-Refine uses one LLM to generate, give feedback and refine. (D) Self-Refine trains the model with reinforcement learning on its own feedback. (E) Self-Refine needs a separate, larger model as critic.
>
> **Key points:** B and C.
>
> **B and C.** (A) False: a few demonstrations in the prompt suffice, with no change to the weights. (B) True: the ability emerges with model scale. (C) True. (D) False: no training of any kind, no RL. (E) False: the same model critiques its own output.

> [!exam]- Which statements about Tree of Thoughts are correct? Select all.
> Which statements about Tree of Thoughts (Yao et al., 2023) are correct? (A) It evaluates partial solutions during the search. (B) A separately trained value network scores each state. (C) It can backtrack from a branch that does not lead to a solution. (D) It needs one LLM call per question. (E) Search can be breadth-first or depth-first.
>
> **Key points:** A, C and E.
>
> **A, C and E.** (B) False: the same pre-trained LLM evaluates the states, by a value or a vote; nothing is trained. (D) False: it makes generation and evaluation calls at every step, many in total.

## Flashcards

> [!card]- What counts as reasoning in an LLM?
> Generating thoughts or steps before reaching the final answer.

> [!card]- What does reasoning cost, and what does it buy?
> More tokens, for a higher-quality response.

> [!card]- Why does writing intermediate steps help an autoregressive LLM?
> The written state is in the context, so each next token is an easy, local step.

> [!card]- What must a model track internally when it writes a route plan directly?
> The room it is in, that room's doors, and the route so far.

> [!card]- What is the risk of writing intermediate steps?
> A wrong written step is trusted by everything after it.

> [!card]- Why did diminishing returns of scaling push research towards test-time compute?
> Ever larger models get very expensive; inference compute also improves answers.

> [!card]- How do train-time and test-time compute differ?
> Train-time buys a better model; test-time buys a better answer with the same weights.

> [!card]- What three things do the DeepSeek-R1 authors say unlock reasoning?
> Hard reasoning questions, a reliable verifier, sufficient compute for RL.

> [!card]- How does few-shot chain-of-thought prompting work?
> Add a few demonstrations of worked reasoning steps to the prompt.

> [!card]- Which model sizes gain from chain-of-thought prompting, according to Wei et al.?
> Sufficiently large ones; the ability emerges with scale.

> [!card]- Does chain-of-thought prompting (Wei et al.) change the model's weights?
> No: prompting alone, with a few demonstrations.

> [!card]- A prompt adds "Let's think step by step" and no examples. Which technique?
> Zero-shot chain-of-thought.

> [!card]- How does zero-shot CoT differ from few-shot CoT?
> No demonstrations: only an instruction to think step by step.

> [!card]- What are the two stages of zero-shot CoT?
> Generate the reasoning; then extract the final answer ("The answer is").

> [!card]- Which three error types of zero-shot CoT does plan-and-solve address?
> Skipped steps, calculation errors, misunderstanding the problem.

> [!card]- What does plan-and-solve ask the model to do?
> Understand the problem and devise a plan, then carry it out step by step.

> [!card]- How does plan-and-solve differ from zero-shot CoT?
> It asks for a plan first, then step-by-step execution of that plan.

> [!card]- How many LLM calls does plan-and-solve need?
> One: plan and execution in the same call.

> [!card]- Why does writing a plan first reduce skipped steps?
> The plan lists every subtask up front.

> [!card]- Describe Self-Refine in one line.
> One LLM improves its own output in a loop: draft, critique, revise.

> [!card]- What does Self-Refine not need?
> Supervised training data, extra training, reinforcement learning, or a second model.

> [!card]- How many LLM calls does Self-Refine make with $R$ rounds of separate feedback and refinement?
> $1 + 2R$.

> [!card]- Why can Self-Refine fail to fix a wrong answer?
> The critic is the same model, with the same blind spots.

> [!card]- What idea is self-consistency based on?
> Answers reached by several independent reasoning paths are more likely correct.

> [!card]- How does self-consistency choose its final answer?
> Majority vote over the sampled paths' final answers.

> [!card]- How many LLM calls does self-consistency with $K$ samples make?
> $K$; the vote is done in code.

> [!card]- Why must self-consistency sample its chains with randomness?
> Identical chains would repeat the same mistake; the vote needs diverse paths.

> [!card]- Why does self-consistency suit maths better than free-form text?
> Votes need final answers that can be compared for equality.

> [!card]- Which method samples several answers and keeps the one a verifier scores highest?
> Best-of-N.

> [!card]- What distinguishes best-of-N from self-consistency?
> Best-of-N selects by verifier score; self-consistency by frequency.

> [!card]- When can best-of-N find a correct answer that self-consistency misses?
> When only a minority of samples is correct and the verifier spots it.

> [!card]- What does tree of thoughts evaluate that self-consistency and best-of-N do not?
> Intermediate reasoning steps (partial solutions).

> [!card]- How does Tree of Thoughts differ from self-consistency?
> It scores and prunes partial chains; self-consistency votes on finished answers.

> [!card]- What limitation of left-to-right generation motivates Tree of Thoughts?
> It cannot explore alternatives, look ahead or backtrack when early choices matter.

> [!card]- Who evaluates the partial solutions in Tree of Thoughts?
> The same LLM, by valuing each state or voting between them.

> [!card]- Which two search algorithms does Tree of Thoughts use?
> Breadth-first search and depth-first search with backtracking.

> [!card]- Does Tree of Thoughts need training or an extra model?
> No: a pre-trained LLM generates and evaluates.

> [!card]- On which kind of task does Tree of Thoughts beat chain-of-thought most clearly?
> Tasks needing planning or search, such as the Game of 24.

> [!card]- In the analogy between tree of thoughts and AlphaGo's MCTS, what plays the value network?
> The LLM scoring partial solutions.

> [!card]- Which techniques need only one LLM call per question?
> Few-shot CoT, zero-shot CoT in one prompt, plan-and-solve.

> [!card]- Why do Self-Refine, self-consistency and Tree of Thoughts need several calls?
> They loop, sample several answers, or search over steps.

> [!card]- How does the reasoning-teachers method work?
> A large teacher answers with zero-shot CoT; a small student is fine-tuned on its samples.

> [!card]- In DeepSeek-R1's RL formulation, what is the policy?
> The language model itself, $\pi_\theta(a_t \mid s_t)$.

> [!card]- In DeepSeek-R1's RL formulation, what is the state $s_t$?
> The original question plus the tokens generated so far.

> [!card]- In DeepSeek-R1's RL formulation, what is an action?
> The next token; the action space is the vocabulary.

> [!card]- What does DeepSeek-R1's reward check?
> Final-answer accuracy, and the format: reasoning inside the required tags.

> [!card]- Why does DeepSeek-R1 avoid a neural reward model for reasoning?
> Large-scale RL learns to exploit it (reward hacking); retraining it is costly.

> [!card]- Why is DeepSeek-R1's reward sparse?
> It arrives only once the whole response is finished.

> [!card]- What is a critic in PPO?
> A second network trained to predict the expected reward from a state.

> [!card]- Which RL algorithm, similar to PPO but without a critic, trains DeepSeek-R1?
> GRPO (Group Relative Policy Optimization).

> [!card]- How does GRPO judge a sampled answer?
> Relative to other answers sampled for the same question.

> [!card]- Why does a GRPO group where every answer is correct teach nothing?
> Nothing stands out, so no answer is pushed up or down.

> [!card]- Why would rewards at intermediate steps help train reasoning models?
> An outcome reward doesn't say which step went wrong.

> [!card]- True or false: zero-shot chain-of-thought needs worked examples in the prompt.
> **False.** It needs only "Let's think step by step"; few-shot CoT uses examples.

> [!card]- True or false: plan-and-solve needs one LLM call per question.
> **True.** It plans and carries out the plan in the same call.

> [!card]- True or false: Self-Refine trains the model with reinforcement learning.
> **False.** It needs no training at all; one LLM drafts, critiques and revises.

> [!card]- True or false: self-consistency needs a trained verifier.
> **False.** It uses a majority vote; best-of-N needs the verifier.

> [!card]- True or false: in Tree of Thoughts the same LLM both proposes and evaluates thoughts.
> **True.** It generates the next steps and also scores them.

> [!card]- True or false: in DeepSeek-R1's RL, each action is a complete answer.
> **False.** Each action is a token; a complete answer is an episode.

> [!card]- True or false: in DeepSeek-R1's RL, a process reward model scores every reasoning step.
> **False.** The reward is rule-based, on final-answer accuracy and format.

> [!card]- Multiple selection: which need only one LLM call per question? (A) Few-shot CoT (B) Self-Refine (C) Plan-and-solve (D) Self-consistency with K = 5
> **A and C.** Self-Refine loops; self-consistency makes 5 calls.

> [!card]- Multiple selection: which are training-time methods for reasoning? (A) Supervised fine-tuning on teacher reasoning (B) Self-refine (C) Reinforcement learning with GRPO (D) Tree of thoughts
> **A and C.** B and D act at inference time.

> [!card]- Multiple selection: which are true of GRPO in DeepSeek-R1? (A) No critic network (B) Compares answers to the same question (C) A neural reward model scores each step (D) Similar to PPO
> **A, B and D.** The reward is rule-based; no neural reward model.

## Links

- **Course:** [[AGAI - Overview|Course overview]]
- **Same week:** [[AGAI-L07a - How Agents Decide]] (Annet's part of Lecture 7: decision making); [[AGAI-Lab03 - Reasoning, Memory and Tools]] (prompting techniques on the Coin House); [[AGAI-L08 - Tools, Memory and Planning]] (memory, tools, planning)
- **Earlier lectures:** [[AGAI-L06a - From Deep MARL to Reasoning]] (System 1 and System 2, text generation as RL, MCTS in AlphaGo); [[AGAI-L01 - Agents, Multiagent Systems and Agentic AI]] (reasoning LLMs, ReAct, planning)
- **Concepts:** [[Chain-of-Thought Prompting]], [[Autoregressive Generation]], [[In-Context Learning]], [[Scaling Laws]], [[Test-Time Compute Scaling]], [[Self-Refine]], [[Self-Consistency]], [[Tree of Thoughts]], [[Supervised Fine-Tuning (SFT)]], [[DeepSeek-R1]], [[GRPO]], [[PPO]], [[Reward Hacking]], [[Reflexion]], [[Policy Gradient Methods]], [[Markov Decision Process]], [[Monte Carlo Tree Search (MCTS)]], [[Large Language Models (LLM)]], [[LLM Agent]]
- **Source:** Agentic Artificial Intelligence, Lecture 7 (part 2), "Reasoning", Fernando Santos, MSc AI, UvA, 17 November 2026
- **Papers cited:** J. Kaplan et al., "Scaling laws for neural language models", arXiv:2001.08361 (2020). T. Brown et al., "Language models are few-shot learners", NeurIPS 2020. C. Snell, J. Lee, K. Xu and A. Kumar, "Scaling LLM test-time compute optimally can be more effective than scaling model parameters", arXiv:2408.03314 (2024). OpenAI, "Learning to reason with LLMs" (12 September 2024). D. Guo et al., "DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning", *Nature* 645, 633-638 (2025). J. Wei et al., "Chain-of-thought prompting elicits reasoning in large language models", NeurIPS 2022. T. Kojima et al., "Large language models are zero-shot reasoners", NeurIPS 2022. L. Wang et al., "Plan-and-solve prompting: Improving zero-shot chain-of-thought reasoning by large language models", ACL 2023. A. Madaan et al., "Self-refine: Iterative refinement with self-feedback", NeurIPS 2023. X. Wang et al., "Self-consistency improves chain of thought reasoning in language models", ICLR 2023. S. Yao et al., "Tree of thoughts: Deliberate problem solving with large language models", NeurIPS 2023. N. Ho et al., "Large language models are reasoning teachers", ACL 2023.
- **Background:** best-of-N with a trained verifier goes back to K. Cobbe et al., "Training verifiers to solve math word problems", arXiv:2110.14168 (2021). Z. Shao et al., "DeepSeekMath: Pushing the limits of mathematical reasoning in open language models", arXiv:2402.03300 (2024), which introduced GRPO.
