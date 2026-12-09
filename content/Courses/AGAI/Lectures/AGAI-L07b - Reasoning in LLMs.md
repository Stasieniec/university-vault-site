---
type: lecture
course: 5204AGAI6Y
week: 4
lecture: 7
date: 2026-11-17
book_sections: []
topics:
  - "[[Chain-of-Thought Prompting]]"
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
> An LLM reasons when it writes thoughts or steps before its final answer: more tokens buy a better answer. Scaling laws show that bigger models, more data and more training compute improve a model predictably but with diminishing returns, so research started spending compute at inference time too, and that also scales. At inference time, with the weights frozen, reasoning is added by prompting for one chain of thought, by sampling several chains and choosing one (majority vote or verifier), or by searching over steps; the methods differ in how many LLM calls they cost. At training time it is added by supervised fine-tuning on reasoning examples from a larger teacher model, or by reinforcement learning, as in DeepSeek-R1, which treats the LLM as a policy over tokens and trains it with GRPO.
>
> Feeds the final exam: the steps, call counts and limitations of each method, which method fits a situation, and DeepSeek-R1's RL formulation. [[AGAI-Lab03 - Reasoning, Memory and Tools|Lab 3]] practised the prompting techniques.

## What reasoning means for an LLM

An LLM reasons when it **generates thoughts (or steps) before reaching the final answer**. Take this question:

> A bat and a ball cost €1.10 together. The bat costs €1 more than the ball. How much does the ball cost?

A **direct answer** gives only the result ("The ball costs €0.05"). An **answer with reasoning** writes the working first: let $x$ be the ball's price, so $x + (x + 1) = 1.10$, $2x = 0.10$, $x = €0.05$. Reasoning costs **more tokens** and buys a **higher-quality response**. (Outside the course material: the tempting answer, €0.10, is wrong.)

[[AGAI-L06a - From Deep MARL to Reasoning#From RL to agentic AI|Lecture 6a]] named two modes of thinking: **System 1**, fast and intuitive (immediate action), and **System 2**, slow and deliberate (such as search). A plain LLM is System 1 only, producing the next token without deliberation. The methods below add something closer to System 2.

## Scaling laws hit diminishing returns

**[[Scaling Laws]]** (Kaplan et al.) study how increasing **model size**, **training data** and **computational resources** affects model performance. Test loss falls as a **power law** in each of the three, a straight line on log-log axes:

$$L(X) = \left(\frac{X}{X_c}\right)^{-\alpha_X}, \qquad X \in \{C, D, N\}$$

where:
- $L$ is the test loss (lower is better)
- $C$ is training compute, $D$ the dataset size in tokens, $N$ the number of parameters
- $X_c$ is a fitted constant and $\alpha_X$ a small fitted exponent

Intuition: multiplying $X$ by a fixed factor always multiplies the loss by the same fixed factor, however large $X$ already is.

Two consequences:

- **Predictable improvement.** More size, data and compute reliably lower the loss, so you can forecast what the next, larger model will do.
- **Diminishing marginal returns.** Because the exponent is small, each fixed improvement costs a multiple of the previous one. Worked here: with $\alpha = 0.05$, ten times more compute multiplies the loss by $10^{-0.05} \approx 0.89$, an 11% cut; the next 11% cut needs ten times more again.

Ever larger models become very expensive. Hence the question: **could we get more performance by allocating some compute to inference?**

### Signs that inference-time compute helps

- **[[In-Context Learning|In-context learning]]** (shown with GPT-3): a sufficiently large LLM learns a new task just from instructions or a **few** examples in its input, with no change to its weights. What goes into the prompt already improves performance.
- **Scaling laws hold at inference time too** ([[Test-Time Compute Scaling]], Snell et al.): giving an LLM **additional computation at test time** yields better responses, and spending it well can be more effective than scaling model parameters. As the generation budget (how many samples or revisions are allowed) grows, accuracy climbs steadily for every method, and from two samples up, choosing with a **verifier** (best-of-N, below, with votes weighted by the verifier's scores) beats a plain **majority vote**.

### Train-time and test-time compute

This gives two budgets to spend:

- **Train-time compute:** a better *model*, through more or better training.
- **Test-time compute** (inference-time compute): a better *answer* from the same weights, through more computation when the question is asked: thinking longer, sampling more, searching.

Reasoning models use both. OpenAI reports that **o1**, trained with RL to think in a long chain before answering, improves with more RL (train-time) and with more thinking time (test-time). **[[DeepSeek-R1]]** does the same openly. Its authors write that the key to unlocking reasoning is **hard reasoning questions, a reliable verifier and sufficient computational resources for RL**, and that behaviours such as **self-verification and reflection** seemed to **emerge organically** during RL.

## How to enable or improve reasoning

Methods act either at **inference time**, with the weights frozen, or at **training time**, by changing the weights. Inference-time methods are compared by their cost in **LLM calls**.

## Inference time: prompting a single chain

### Few-shot chain-of-thought

**[[Chain-of-Thought Prompting|Chain-of-thought (CoT) prompting]]** (Wei et al.) adds a **few demonstrations of reasoning steps** to the prompt. The model imitates the format, writes its own steps for the new question, and solves more multi-step problems.

> [!example] Few-shot CoT
> The prompt holds one solved question with its working ("Roger started with 5 balls. 2 cans of 3 tennis balls each is 6 tennis balls. 5 + 6 = 11. The answer is 11."), then the new question about 23 apples, 20 used and 6 bought. The model answers in the same style: "23 - 20 = 3 ... 3 + 6 = 9. The answer is 9."

**LLM calls: 1.** The cost is a longer prompt and the human effort of writing good demonstrations.

### Zero-shot chain-of-thought

Kojima et al. found that LLMs do significantly better on reasoning tasks simply by adding **"Let's think step by step."**, with no examples. Two stages:

1. **Generate the reasoning:** the question followed by "Let's think step by step."
2. **Extract the final answer:** the question, the generated reasoning and "The answer is" are fed back, so the answer comes out in a form that can be read off.

**LLM calls: 2.** If one prompt asks for the reasoning and then the answer on a fixed last line, as in Lab 3, it is 1.

### Plan-and-solve

The limitation of zero-shot CoT: asking to think step by step **does not guarantee that the model organises its reasoning correctly**. Its errors are **calculation errors**, **skipped steps** and **misunderstanding** the question.

**Plan-and-solve** (Wang et al.) instead:

1. asks the LLM to **develop a plan** (split the task into subtasks);
2. then asks it to **execute that plan**.

The plan lists every subtask up front, so the model is less likely to **skip steps**.

**LLM calls: 1 or 2:** plan and execution in one prompt (Lab 3), or the plan in its own call so it can be checked first.

### Self-refine

**[[Self-Refine]]** (Madaan et al.) uses **the same LLM** to improve its own answer:

1. Generate an initial answer.
2. Ask the LLM for **feedback** on the answer.
3. Ask the LLM to **improve** the answer using that feedback.
4. Repeat steps 2 and 3 until a **stopping condition** (a fixed number of rounds, or feedback that finds nothing left to fix).

**LLM calls: $1 + 2R$** for $R$ rounds with separate feedback and refinement calls; if the loop stops on the feedback, the number is not known in advance. (Lab 3 merges feedback and refinement into one call per round.) No training and no external reward are involved: the model is generator, critic and editor. That is also its weakness: the critic has the same blind spots as the writer.

## Inference time: many chains, then choose

### Self-consistency

The idea: **if several different reasoning paths independently arrive at the same answer, that answer is more likely to be correct.** **[[Self-Consistency]]** (Wang et al.):

1. **Sample** multiple CoT answers, with randomness so the paths differ (identical chains would only repeat one mistake).
2. **Aggregate** them by final answer, ignoring how each got there.
3. **Return the most common answer** (majority vote).

$$\hat{a} = \arg\max_{a} \sum_{i=1}^{K} \mathbb{1}[a_i = a]$$

where $a_i$ is the final answer of the $i$-th of $K$ sampled paths and $\mathbb{1}[\cdot]$ is 1 when its condition holds, 0 otherwise. In words: count how many paths ended in each answer and return the answer with the most.

> [!example] Self-consistency on the bat and ball (worked here)
> Five sampled chains end in €0.05, €0.10, €0.05, €0.05, €0.10. The vote returns €0.05, three to two. A single CoT call could just as well have returned one of the wrong chains.

**LLM calls: K**, one per sampled path; the vote is ordinary code. It needs final answers that can be compared for equality (a number, a choice, a plan), so it suits maths and planning better than free-form text.

### Best-of-N

Best-of-N starts the same way, **generating multiple alternatives**, but selects differently: it **evaluates the alternatives and chooses the best one**, not the most common.

1. **Sample** $N$ reasoning processes.
2. **Score** each with a **reward model** (a **verifier**).
3. **Choose** the best answer by score.

$$\hat{y} = y_{i^*}, \qquad i^* = \arg\max_{i} \, r(x, y_i)$$

where $x$ is the question, $y_i$ the $i$-th of $N$ sampled responses and $r$ the verifier's score. In words: return the single response the verifier rates highest, however many other samples agree with it.

**LLM calls: N** generations plus **N verifier evaluations**. The result is capped by the verifier's quality. In exchange, a verifier can pick a correct minority answer that a majority vote would discard.

## Inference time: search over thoughts

### Tree of thoughts

Self-consistency and best-of-N judge only **finished** answers. **[[Tree of Thoughts]]** (Yao et al.) **explores the reasoning paths directly** and **evaluates intermediate steps**:

- The LLM generates **several possible next steps** (thoughts) from the current partial solution.
- It **evaluates these alternatives**: the evaluator is also the LLM.
- It **selects promising branches** to continue.
- It can **backtrack** if a branch does not lead to a solution.

Set against the other styles:

- **IO prompting** (plain input-output prompting) maps the input straight to the output.
- **CoT** writes one chain of thoughts.
- **Self-consistency (CoT-SC)** runs several chains independently and votes at the end.
- **Tree of thoughts** branches at every step, scores the partial chains, prunes the bad ones and follows the good ones down to the output.

It resembles tree search in games: AlphaGo's guided [[Monte Carlo Tree Search (MCTS)|MCTS]] ([[AGAI-L06a - From Deep MARL to Reasoning#AlphaGo: search guided by two networks|Lecture 6a]]), where a policy network proposes promising moves and a value network scores positions. The LLM as generator plays the policy network, the LLM as evaluator the value network.

**LLM calls: many:** a generation and an evaluation call for every candidate step, more with backtracking.

### The inference-time methods compared

| Method | Picks the answer by | LLM calls |
|---|---|---|
| Few-shot CoT | the one chain | 1 |
| Zero-shot CoT | the one chain | 2 (or 1) |
| Plan-and-solve | the one chain | 1 or 2 |
| Self-refine | last revision | $1 + 2R$ |
| Self-consistency | majority vote | $K$ |
| Best-of-N | verifier score | $N$ + $N$ scores |
| Tree of thoughts | search | many |

Lab 3 compared these on a text version of the Coin Game and asked for a technique of your own within at most 3 LLM calls per task.

## Training time: changing the weights

### Supervised fine-tuning on reasoning examples

**[[Supervised Fine-Tuning (SFT)]]** for reasoning changes the model's parameters using **high-quality reasoning examples with step-by-step explanations**: questions paired with worked solutions. Where do the examples come from?

- **Human-annotated data**, which is costly.
- **Larger LLMs.** In "reasoning teachers" (Ho et al.), a **large teacher** is prompted with **zero-shot CoT** on a set of questions, its **reasoning samples** are collected, and a **small student** is fine-tuned on them.

```mermaid
flowchart LR
  Q[questions] -->|prompt| T[large teacher]
  T -->|zero-shot CoT| R[reasoning samples]
  R -->|fine-tuning| S[small student]
```

The student learns to reason the way the teacher does, at a fraction of the size: a form of knowledge distillation.

### Reinforcement learning

Instead of giving training examples, **let the model generate solutions, evaluate their quality with a reward system, and optimise the model to produce better solutions.** This is how o1 and DeepSeek-R1 were trained.

**DeepSeek-R1** incentivises the model to **discover** effective reasoning strategies through [[Reinforcement Learning|RL]]. Generation is framed as a **finite-horizon, episodic [[Markov Decision Process|MDP]] with sparse rewards**, the same framing as text generation as RL in [[AGAI-L06a - From Deep MARL to Reasoning#From RL to agentic AI|Lecture 6a]]:

> [!definition] DeepSeek-R1's RL formulation
> The **policy is the language model itself**, $\pi_\theta(a_t \mid s_t)$, where:
> - $\theta$: the LLM's parameters
> - $s_t$: the original question plus the tokens generated so far
> - $a_t$: the next token (the **action space is the token vocabulary**)
> - **reward**: **accuracy + format**

Reading the pieces (worked here): **accuracy** rewards a correct final answer, **format** a response in the required format. The next state is the current one with the chosen token appended, so transitions are deterministic. An episode is one complete response, ending at the end-of-sequence token or a length limit, so the horizon is finite. The reward arrives only once the response is finished, so it is sparse.

The weights are adjusted with a [[Policy Gradient Methods|policy gradient]] method, which makes high-reward responses more likely. Such methods usually compare each response's reward with a **baseline**, the reward it was expected to get, and push up only what beats it.

> [!definition] GRPO (Group Relative Policy Optimization)
> Similar to [[PPO]], but it **avoids the extra critic** model, which saves computation. A **critic** is a second network, as large as the LLM, trained to predict the expected reward from a state; PPO uses it as the baseline. Instead of training a separate critic, [[GRPO]] **estimates the relative quality of a solution by comparing it with other solutions generated for the same question.**

Outside the course material, the exact comparison: sample a group of $G$ responses to one question and use each one's standardised reward within the group as its advantage (how much better than expected it did):

$$\hat{A}_i = \frac{r_i - \operatorname{mean}(r_1, \dots, r_G)}{\operatorname{std}(r_1, \dots, r_G)}$$

Intuition: the group's average reward takes the place of PPO's critic as the baseline, so above-average responses become more likely and below-average ones less likely.

> [!example] One GRPO group (worked here)
> Four sampled answers to one maths question get rewards 1, 0, 0, 1. Mean 0.5, (population) standard deviation 0.5, so the advantages are +1, -1, -1, +1: the two correct chains are reinforced token by token, the two wrong ones pushed down. If all four had been correct, nothing would stand out, so no response would be pushed up or down. This suggests why **hard** questions matter: the model must sometimes fail for the comparison to carry a signal.

In the RL-only version, **DeepSeek-R1-Zero**, nobody tells the model how to reason; only outcomes are rewarded. Behaviours that raise the chance of a correct answer, such as checking its own work and reconsidering a step, get reinforced. That is how self-verification and reflection "emerged organically".

### Gemma 4 e4b: thinking you can switch off

**Gemma 4 e4b** has **configurable thinking modes**: Ollama (a tool for running models locally) switches its thinking **on and off at runtime**. Lab 3 turns it off, so the prompting techniques are measured on a model that is not reasoning by itself.

## What is still hard

- **Reliability:** getting the correct answer **systematically**, and not only on a good sample.
- **Sensitivity to the prompt:** small wording changes still change results; prompting is "still magic".
- **Better rewards:** how to collect higher-quality rewards, **also at intermediate steps**. An outcome reward says only whether the final answer was right, not which step went wrong.
- **Verbosity:** reasoning models are sometimes too verbose; how to balance answer quality against the number of tokens.

## What to be able to answer

- What reasoning in an LLM is, its cost and its benefit.
- Scaling laws (power law, diminishing returns) and why they motivate test-time compute; train-time against test-time compute.
- Each inference-time method: its steps, what it fixes, how it picks the answer, how many LLM calls; which one fits a situation.
- Self-consistency against best-of-N against tree of thoughts; IO prompting, CoT, CoT-SC and tree of thoughts side by side.
- Where SFT reasoning examples come from (reasoning teachers).
- DeepSeek-R1's MDP (policy, state, action, reward), GRPO against PPO, what is needed and what emerged.
- The open challenges of reasoning models.

Full model answers are in the exam questions below.

## Exam questions

> [!exam]- (a) What does "reasoning" mean for an LLM, and what is its trade-off? (b) Explain what scaling laws say and why they pushed research towards test-time compute. (c) Distinguish train-time from test-time compute, with one method of each.
> **Key points:** thoughts or steps before the final answer, more tokens for a better answer; loss falls as a predictable power law in model size, data and compute, with diminishing returns; so spend compute at inference as well (in-context learning, test-time scaling); train-time compute: a better model by training (SFT, RL); test-time compute: a better answer at inference (CoT, self-consistency).
>
> (a) An LLM reasons when it generates thoughts or intermediate steps before the final answer, as in solving the bat-and-ball question by writing $x + (x+1) = 1.10$ first. The trade-off: more tokens for a higher-quality response.
>
> (b) Scaling laws study how model size, training data and training compute affect performance. Test loss falls as a power law in each, a straight line on log-log axes, so improvements are predictable. But the exponents are small, so returns diminish: each further gain needs a multiple of the previous resources, and ever larger models become very expensive. The question became whether some compute could go to inference instead. In-context learning already showed that a large model improves from instructions or examples in its prompt, and test-time scaling results showed that accuracy also rises with compute spent at inference, in some cases more effectively than scaling parameters.
>
> (c) Train-time compute buys a better model through training, for example supervised fine-tuning on reasoning examples or RL as in DeepSeek-R1. Test-time compute buys a better answer through more computation at inference with the same weights, for example chain-of-thought prompting or self-consistency. OpenAI reports o1 improves with both more RL and more thinking time.

> [!exam]- (a) Describe zero-shot chain-of-thought and how it differs from few-shot chain-of-thought. (b) What limitation of zero-shot CoT does plan-and-solve address, and how? (c) Describe self-refine and give its number of LLM calls.
> **Key points:** few-shot CoT: worked demonstrations in the prompt, 1 call; zero-shot CoT: "Let's think step by step", then answer extraction, 2 calls (1 in a single prompt); step by step doesn't ensure organised reasoning (calculation errors, skipped steps, misunderstanding); plan-and-solve: plan first, then execute, fewer skipped steps; self-refine: answer, feedback, improve, repeat, $1 + 2R$ calls.
>
> (a) Few-shot CoT puts a few demonstrations of worked reasoning in the prompt and the model imitates their step-by-step format, in one call. Zero-shot CoT uses no examples: it appends "Let's think step by step" to the question. In two stages it first generates the reasoning, then feeds the reasoning back with "The answer is" to extract the final answer, so 2 calls (1 if one prompt asks for the answer on a fixed last line).
>
> (b) Asking a model to think step by step does not guarantee it organises its reasoning correctly: it makes calculation errors, skips steps or misunderstands the question. Plan-and-solve first asks the model to develop a plan, splitting the task into subtasks, and then to execute that plan, in one prompt or as two calls. Because the plan lists every subtask up front, the model is less likely to skip steps.
>
> (c) Self-refine uses the same LLM to improve its answer: generate an initial answer, ask the LLM for feedback on it, ask it to improve the answer using the feedback, and repeat until a stopping condition (a round limit, or feedback with nothing left to fix). With separate feedback and refinement calls that is $1 + 2R$ calls for $R$ rounds; no training or external reward is used.

> [!exam]- (a) Describe self-consistency and best-of-N, and how many LLM calls each needs. (b) What does best-of-N need that self-consistency does not, and when can it pick a better answer? (c) How does tree of thoughts differ from both, and which search method does it resemble?
> **Key points:** self-consistency: diverse chains, majority vote over final answers, $K$ calls; best-of-N: $N$ samples scored by a verifier, $N$ calls plus $N$ evaluations; best-of-N is capped by its verifier but can pick a correct minority answer; tree of thoughts generates, evaluates and prunes intermediate steps, with backtracking; resembles AlphaGo's guided MCTS (proposer as policy network, evaluator as value network), with many more calls.
>
> (a) Self-consistency rests on the idea that if several different reasoning paths independently reach the same answer, it is more likely correct. It samples $K$ diverse chain-of-thought answers, groups them by final answer and returns the most common one: $K$ LLM calls, with the vote done in code. Best-of-N also samples $N$ alternatives, but scores each with a reward model (verifier) and returns the highest-scoring one: $N$ generation calls plus $N$ verifier evaluations.
>
> (b) Best-of-N needs a verifier, and its answers are only as good as the verifier's judgement. In exchange it can select a correct answer that only a minority of samples reached, which a majority vote would discard. Self-consistency needs no extra model but needs comparable final answers.
>
> (c) Both judge only finished answers. Tree of thoughts explores the reasoning paths directly and evaluates intermediate steps: the LLM proposes several possible next steps, the LLM also evaluates them, promising branches are expanded, and the search backtracks from branches that do not lead to a solution. It resembles AlphaGo's guided MCTS: the LLM as generator plays the policy network (proposing moves), the LLM as evaluator the value network (scoring positions). It needs many more LLM calls: a generation and an evaluation call for every candidate step.

> [!exam]- (a) Formulate reasoning training in DeepSeek-R1 as an RL problem: policy, state, action, reward, and type of MDP. (b) How does GRPO differ from PPO? (c) What do the DeepSeek-R1 authors say is needed, and what emerged? (d) Give the alternative of supervised fine-tuning on reasoning examples, and where such examples can come from.
> **Key points:** policy = the LLM, state = question plus tokens so far, action = next token, reward = accuracy + format; finite-horizon, episodic MDP with sparse rewards; GRPO: like PPO without a critic, comparing solutions to the same question; hard questions, a reliable verifier and RL compute, with self-verification and reflection emerging; SFT on step-by-step examples from humans or a large teacher's zero-shot CoT.
>
> (a) The policy is the language model itself, $\pi_\theta(a_t \mid s_t)$, with $\theta$ the LLM's parameters. The state $s_t$ is the original question plus the tokens generated so far; the action $a_t$ is the next token, so the action space is the token vocabulary. The reward combines accuracy (is the final answer correct) and format (is the response in the required format). It is a finite-horizon, episodic MDP: one response is one episode. Rewards are sparse because they come only at the end.
>
> (b) PPO trains a critic, a second network as large as the LLM that predicts the expected reward from a state, and uses it as the baseline each response is compared against. GRPO, similar to PPO otherwise, avoids the critic to save computation: it samples several solutions to the same question and estimates each one's relative quality by comparing it with the others. Solutions that compare well become more likely.
>
> (c) The authors name hard reasoning questions, a reliable verifier and sufficient compute for RL. Behaviours such as self-verification and reflection seemed to emerge organically during RL training: in the RL-only model (DeepSeek-R1-Zero) they were never demonstrated, only rewarded indirectly because they lead to correct answers.
>
> (d) Supervised fine-tuning changes the parameters using high-quality reasoning examples with step-by-step explanations. Human-annotated examples are costly, so larger LLMs can write them: in reasoning teachers, a large teacher is prompted with zero-shot CoT on many questions, its reasoning samples are collected and a small student is fine-tuned on them. The student learns from the teacher's examples, while RL lets the model discover strategies from rewards.

> [!exam]- Multiple choice (one answer). A self-refine loop generates an initial answer and then runs 3 rounds, each with a separate feedback call and a separate refinement call. How many LLM calls does it make? (A) 3 (B) 4 (C) 6 (D) 7
> **Key points:** D; 1 initial + 2 per round × 3.
>
> **D, 7.** One call for the initial answer plus two calls (feedback, refinement) in each of 3 rounds.

> [!exam]- Multiple choice (select all that apply). Which of these improve reasoning at inference time, without changing the model's weights? (A) Fine-tuning a small student on a large teacher's reasoning samples (B) Self-consistency (C) Training with GRPO (D) Tree of thoughts
> **Key points:** B and D; A is supervised fine-tuning, C is reinforcement learning, both training time.
>
> **B and D.** Self-consistency and tree of thoughts only change how the model is called and how answers are chosen. A (reasoning teachers) and C (GRPO) update the weights.

> [!exam]- Multiple choice (select all that apply). Which statements about GRPO, as used for DeepSeek-R1, are true? (A) It avoids training a separate critic model (B) It judges a solution by comparing it with other solutions to the same question (C) It requires human-written reasoning traces (D) It is similar to PPO
> **Key points:** A, B and D; C is false: the RL learns from rewards on generated solutions.
>
> **A, B and D.** GRPO is PPO-like, drops the critic, and estimates relative quality within a group of solutions to the same question. It needs only rewards on the model's own generated solutions, so C is false.

## Flashcards

> [!card]- What counts as reasoning in an LLM?
> Generating thoughts or steps before reaching the final answer.

> [!card]- What does making an LLM reason cost?
> More tokens.

> [!card]- Which three resources do scaling laws vary?
> Model size, training data, training compute.

> [!card]- What functional form do scaling laws take?
> A power law: a straight line on log-log axes.

> [!card]- Why do scaling laws imply diminishing returns?
> The exponent is small, so each fixed gain needs a multiple of the resources.

> [!card]- Why did diminishing returns push research towards test-time compute?
> Ever larger models get very expensive; inference compute is a second budget that also scales.

> [!card]- What is in-context learning?
> A large LLM learns a new task from instructions or a few examples in its input.

> [!card]- What does test-time compute scaling show?
> Extra computation at test time improves answers, sometimes more than scaling parameters.

> [!card]- How do train-time and test-time compute differ?
> Train-time buys a better model; test-time buys a better answer at inference.

> [!card]- What three things do the DeepSeek-R1 authors say unlock reasoning?
> Hard reasoning questions, a reliable verifier, sufficient compute for RL.

> [!card]- Which reasoning behaviours emerged in DeepSeek-R1 during RL?
> Self-verification and reflection.

> [!card]- How does few-shot chain-of-thought prompting work?
> Add a few demonstrations of worked reasoning steps to the prompt.

> [!card]- How does zero-shot CoT differ from few-shot CoT?
> No demonstrations: only an instruction to think step by step.

> [!card]- What are the two stages of zero-shot CoT?
> Generate the reasoning; then extract the final answer ("The answer is").

> [!card]- What limitation of zero-shot CoT motivates plan-and-solve?
> Thinking step by step doesn't guarantee correctly organised reasoning.

> [!card]- What are the two steps of plan-and-solve?
> Develop a plan, then execute it.

> [!card]- Which three error types of zero-shot CoT motivate plan-and-solve?
> Calculation errors, skipped steps, misunderstanding.

> [!card]- Why does writing a plan first reduce skipped steps?
> The plan lists every subtask up front.

> [!card]- What are the steps of self-refine?
> Initial answer, feedback by the same LLM, improve with the feedback, repeat until stopping.

> [!card]- How many LLM calls does self-refine make with $R$ rounds of separate feedback and refinement?
> $1 + 2R$.

> [!card]- Why can self-refine fail to fix a wrong answer?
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

> [!card]- How many calls does best-of-N with $N$ samples make?
> $N$ generations plus $N$ verifier evaluations.

> [!card]- What distinguishes best-of-N from self-consistency?
> Best-of-N selects by verifier score; self-consistency by frequency.

> [!card]- Why can best-of-N find a correct answer that self-consistency misses?
> A verifier can pick a correct minority answer that a vote discards.

> [!card]- What does tree of thoughts evaluate that self-consistency and best-of-N do not?
> Intermediate reasoning steps (partial solutions).

> [!card]- What are the four steps of tree of thoughts?
> Generate several next steps, evaluate them, select promising branches, backtrack from dead ends.

> [!card]- What is IO prompting?
> Plain input-output prompting: the input maps straight to the output, with no chain.

> [!card]- In the analogy between tree of thoughts and AlphaGo's MCTS, what plays the value network?
> The LLM scoring partial solutions.

> [!card]- How does the reasoning-teachers method work?
> A large teacher answers questions with zero-shot CoT; a small student is fine-tuned on its samples.

> [!card]- How does RL improve reasoning without training examples?
> The model generates solutions, a reward system scores them, the model is optimised towards better ones.

> [!card]- In DeepSeek-R1's RL formulation, what is the policy?
> The language model itself, $\pi_\theta(a_t \mid s_t)$.

> [!card]- In DeepSeek-R1's RL formulation, what is the state $s_t$?
> The original question plus the tokens generated so far.

> [!card]- In DeepSeek-R1's RL formulation, what is the action?
> The next token; the action space is the vocabulary.

> [!card]- What is DeepSeek-R1's reward made of?
> Accuracy plus format.

> [!card]- What kind of MDP is reasoning training in DeepSeek-R1?
> Finite-horizon, episodic, with sparse rewards.

> [!card]- Why are the transitions deterministic when text generation is an MDP?
> The next state is the current one with the chosen token appended.

> [!card]- What is a critic in PPO?
> A second network trained to predict the expected reward from a state.

> [!card]- Which RL algorithm, similar to PPO but without a critic, trains DeepSeek-R1?
> GRPO (Group Relative Policy Optimization).

> [!card]- Why does GRPO drop the critic?
> For an LLM the critic is a second network as large as the model: costly.

> [!card]- How does GRPO estimate the quality of a solution?
> By comparing its reward with other solutions to the same question.

> [!card]- What replaces PPO's critic as the baseline in GRPO?
> The rewards of the other solutions sampled for the same question.

> [!card]- Why does a GRPO group where every answer is correct teach nothing?
> There is nothing to compare against, so no response is pushed up or down.

> [!card]- Name the open challenges of reasoning models.
> Reliability, prompt sensitivity, better (intermediate) rewards, verbosity.

> [!card]- Why would rewards at intermediate steps help train reasoning models?
> An outcome reward doesn't say which step went wrong.

> [!card]- True or false: zero-shot chain-of-thought needs worked examples in the prompt.
> **False.** It needs only "Let's think step by step"; few-shot CoT uses examples.

> [!card]- True or false: self-consistency needs a trained verifier.
> **False.** It uses a majority vote; best-of-N needs the verifier.

> [!card]- True or false: in tree of thoughts the same LLM both proposes and evaluates thoughts.
> **True.** It generates the next steps and also scores them.

> [!card]- True or false: GRPO trains a critic to estimate the value of each state.
> **False.** It compares solutions to the same question instead of training a critic.

> [!card]- True or false: in DeepSeek-R1's RL, the reward arrives after every token.
> **False.** It arrives at the end of the response, so it is sparse.

> [!card]- Multiple selection: which methods sample several complete answers and then pick one? (A) Self-consistency (B) Best-of-N (C) Plan-and-solve (D) Few-shot CoT
> **A and B.** C and D produce a single chain.

> [!card]- Multiple selection: which are training-time methods for reasoning? (A) Supervised fine-tuning on teacher reasoning (B) Self-refine (C) Reinforcement learning with GRPO (D) Tree of thoughts
> **A and C.** B and D act at inference time.

> [!card]- Multiple selection: which are parts of the reward in DeepSeek-R1's reasoning RL? (A) Accuracy (B) Format (C) Response length (D) A learned critic's value estimate
> **A and B.** The reward is accuracy plus format; GRPO uses no critic.

## Links

- **Course:** [[AGAI - Overview|Course overview]]
- **Same week:** [[AGAI-L07a - How Agents Decide]] (Annet's part of Lecture 7: decision making); [[AGAI-Lab03 - Reasoning, Memory and Tools]] (prompting techniques on a text Coin Game); [[AGAI-L08 - Tools, Memory and Planning]] (memory, tools, planning)
- **Earlier lectures:** [[AGAI-L06a - From Deep MARL to Reasoning]] (System 1 and System 2, text generation as RL, MCTS in AlphaGo); [[AGAI-L01 - Agents, Multiagent Systems and Agentic AI]] (reasoning LLMs, ReAct, planning)
- **Concepts:** [[Chain-of-Thought Prompting]], [[In-Context Learning]], [[Scaling Laws]], [[Test-Time Compute Scaling]], [[Self-Refine]], [[Self-Consistency]], [[Tree of Thoughts]], [[Supervised Fine-Tuning (SFT)]], [[DeepSeek-R1]], [[GRPO]], [[PPO]], [[Policy Gradient Methods]], [[Markov Decision Process]], [[Monte Carlo Tree Search (MCTS)]], [[Large Language Models (LLM)]], [[LLM Agent]]
- **Source:** Agentic Artificial Intelligence, Lecture 7 (part 2), "Reasoning", Fernando Santos, MSc AI, UvA, 17 November 2026
- **Papers cited:** J. Kaplan et al., "Scaling laws for neural language models", arXiv:2001.08361 (2020). T. Brown et al., "Language models are few-shot learners", NeurIPS 2020. C. Snell, J. Lee, K. Xu and A. Kumar, "Scaling LLM test-time compute optimally can be more effective than scaling model parameters", arXiv:2408.03314 (2024). OpenAI, "Learning to reason with LLMs" (12 September 2024). D. Guo et al., "DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning", *Nature* 645, 633-638 (2025). J. Wei et al., "Chain-of-thought prompting elicits reasoning in large language models", NeurIPS 2022. T. Kojima et al., "Large language models are zero-shot reasoners", NeurIPS 2022. L. Wang et al., "Plan-and-solve prompting: Improving zero-shot chain-of-thought reasoning by large language models", ACL 2023. A. Madaan et al., "Self-refine: Iterative refinement with self-feedback", NeurIPS 2023. X. Wang et al., "Self-consistency improves chain of thought reasoning in language models", ICLR 2023. S. Yao et al., "Tree of thoughts: Deliberate problem solving with large language models", NeurIPS 2023. N. Ho et al., "Large language models are reasoning teachers", ACL 2023.
- **Background:** best-of-N with a trained verifier goes back to K. Cobbe et al., "Training verifiers to solve math word problems", arXiv:2110.14168 (2021). Z. Shao et al., "DeepSeekMath: Pushing the limits of mathematical reasoning in open language models", arXiv:2402.03300 (2024), which introduced GRPO.
