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
> An LLM reasons when it writes thoughts or steps before its final answer: more tokens, a better answer. Scaling laws show that bigger models, more data and more training compute improve a model predictably but with diminishing returns, so research started spending compute at inference time as well, and that scales too. At inference time, with the weights frozen, reasoning is added by prompting for a chain of thought, sampling several chains and choosing one, or searching over steps; the methods differ in how many LLM calls they cost. At training time it is added by fine-tuning on reasoning examples from a larger teacher model, or by reinforcement learning, as in DeepSeek-R1, which treats the LLM as a policy over tokens and trains it with GRPO.
>
> Feeds the final exam (format not announced, no mock yet). [[AGAI-Lab03 - Reasoning, Memory and Tools|Lab 3]] practised the prompting techniques.

## What reasoning means for an LLM

An LLM reasons when it **generates thoughts (or steps) before reaching the final answer**. Take the bat-and-ball question:

> A bat and a ball cost €1.10 together. The bat costs €1 more than the ball. How much does the ball cost?

A **direct answer** gives only the result ("The ball costs €0.05"). An **answer with reasoning** writes the working first: let $x$ be the ball's price, so $x + (x + 1) = 1.10$, $2x = 0.10$, $x = €0.05$. Reasoning costs **more tokens** and buys a **higher-quality response**. (Outside the course material: this is a classic trick question from human psychology; the intuitive answer is €0.10, which would make the total €1.20.)

Why writing the steps helps (outside the course material): a model produces one token at a time and spends a roughly fixed amount of computation per token (see [[Chain-of-Thought Prompting]]). Asked for the answer straight away, it must produce it in one go. Asked to reason first, every step it writes becomes part of the context the next token is predicted from, so the last line can lean on all the intermediate results.

[[AGAI-L06a - From Deep MARL to Reasoning#From RL to agentic AI|Lecture 6a]] used two modes of thinking: **System 1**, fast and intuitive (immediate action, like AlphaGo's policy network), and **System 2**, slow and deliberate (like AlphaGo's search). A plain LLM is System 1 only, producing the next token without deliberation. The methods below are ways of adding something closer to System 2.

## Scaling laws hit diminishing returns

**[[Scaling Laws]]** study how increasing **model size**, **training data** and **computational resources** affects model performance (Kaplan et al., 2020). On log-log axes, test loss falls along a straight line in each of the three, which means a **power law**:

$$L(X) = \left(\frac{X}{X_c}\right)^{-\alpha_X}, \qquad X \in \{C, D, N\}$$

where:
- $L$ is the test loss of the language model (lower is better)
- $C$ is training compute, $D$ the dataset size in tokens, $N$ the number of parameters
- $X_c$ is a fitted constant and $\alpha_X$ a small fitted exponent

Two consequences:

- **Predictable improvement.** Bigger models, more data and more compute reliably lower the loss, so you can forecast what the next, larger model will do.
- **Diminishing marginal returns.** With a small exponent, each fixed improvement costs a multiple of the previous one. Worked here: with $\alpha = 0.05$, ten times more compute multiplies the loss by $10^{-0.05} \approx 0.89$, an 11% drop; the next 11% drop needs ten times more again.

Making models ever larger becomes very expensive. Hence the question: **could we get more performance by allocating some compute to inference?**

### Signs that inference-time compute helps

The first sign was **[[In-Context Learning|in-context learning]]** (Brown et al., 2020, the GPT-3 paper): a sufficiently large LLM learns a new task simply by receiving instructions or a **few** examples in its input, with no change to its weights. What goes into the prompt already improves performance.

The stronger sign is that **scaling laws hold at inference time too** ([[Test-Time Compute Scaling]]). Snell et al. (2024) show that giving an LLM **additional computation at test time** yields better responses, and that spending it well can be more effective than scaling model parameters. On the MATH benchmark (competition maths problems), as the generation budget (how many samples or revisions the model may produce) doubles:

- accuracy climbs steadily, for every method;
- from two samples up, choosing with a **verifier** (best-of-N, below, with votes weighted by the verifier's scores) beats a plain **majority vote**.

### Train-time and test-time compute

This gives two budgets to spend:

- **Train-time compute:** a better model through more (or better) training.
- **Test-time compute** (or inference-time compute): a better answer through more computation when the question is asked, such as thinking longer, sampling more, or searching.

Two mainstream systems use both. OpenAI's **o1** is trained with reinforcement learning to produce a long internal chain of thought before answering; OpenAI reports that its performance "consistently improves with more reinforcement learning (train-time compute) and with more time spent thinking (test-time compute)". **[[DeepSeek-R1]]** (Guo et al., 2025) does the same openly. Its authors write that the key to unlocking reasoning lies in **hard reasoning questions, a reliable verifier and sufficient computational resources for RL**, and that sophisticated reasoning behaviours, such as **self-verification and reflection**, seemed to **emerge organically** during the RL process.

## How to enable or improve reasoning

Methods act either at **inference time**, with the weights frozen, or at **training time**, by changing the weights. For the inference-time methods the cost is counted in **LLM calls**, given for each below.

## Inference time: prompting a single chain

### Few-shot chain-of-thought

**[[Chain-of-Thought Prompting|Chain-of-thought (CoT) prompting]]** (Wei et al., 2022) adds a **few demonstrations of reasoning steps** to the prompt, building on Brown et al.'s few-shot prompting. The model imitates the format, writes its own steps for the new question, and solves more multi-step reasoning problems.

> [!example] Few-shot CoT (Wei et al.)
> **Prompt:** "Q: Roger has 5 tennis balls. He buys 2 more cans of tennis balls. Each can has 3 tennis balls. How many tennis balls does he have now? A: Roger started with 5 balls. 2 cans of 3 tennis balls each is 6 tennis balls. 5 + 6 = 11. The answer is 11. Q: The cafeteria had 23 apples. If they used 20 to make lunch and bought 6 more, how many apples do they have?"
> **Model output, in the same style:** "... 23 - 20 = 3 ... 3 + 6 = 9. The answer is 9."

**LLM calls: 1.** The cost is a longer prompt and answer, plus the human effort of writing good demonstrations.

### Zero-shot chain-of-thought

Kojima et al. (2022) found that LLMs perform significantly better on reasoning tasks simply by adding **"Let's think step by step."**, with no examples. Their method runs in two stages:

1. **Generate the reasoning:** the question followed by "Let's think step by step."
2. **Extract the final answer:** the question, the generated reasoning and "The answer is" are fed back, so the model states the answer in a form that can be read off.

**LLM calls: 2** in the two-stage form. If the prompt instead asks for the reasoning and then the answer on a fixed last line, as Lab 3's zero-shot CoT prompt does, it is 1 call.

### Plan-and-solve

Zero-shot CoT has a limitation: simply asking an LLM to think step by step **does not guarantee that it will organise its reasoning correctly**. Its errors fall into three kinds: **calculation errors**, **skipped steps** and **misunderstanding** the question.

**Plan-and-solve** (L. Wang et al., 2023) fixes the organisation. Instead of asking directly for step-by-step reasoning:

1. first ask the LLM to **develop a plan** (split the task into subtasks);
2. then ask it to **execute that plan**.

A plan written up front lists every subtask, so the model is less likely to **skip steps**. (Outside the course material: Wang et al.'s extended prompt also asks the model to extract the relevant variables and to calculate intermediate results carefully, which targets **calculation errors**; misunderstanding errors are left unsolved.)

**LLM calls: 1 or 2.** Plan and execution share one prompt in Lab 3 (1 call); a separate answer-extraction stage, or asking for the plan in its own call so it can be checked, makes 2.

### Self-refine

Perhaps the first answer is not the best. **[[Self-Refine]]** (Madaan et al., 2023) uses **the same LLM** to improve its own answer:

1. Generate an initial answer.
2. Ask the LLM to provide **feedback** on the initial answer.
3. Ask the LLM to **improve** the answer using that feedback.
4. Repeat steps 2 and 3 until a **stopping condition** is reached (a fixed number of rounds, or the feedback finds nothing left to fix).

**LLM calls: $1 + 2R$** for $R$ rounds with separate feedback and refinement calls; if the loop stops on the feedback, the number is not known in advance. Lab 3 merges feedback and refinement into one call, so one round is 2 calls in total. No training and no external reward are involved: the model is generator, critic and editor. That is also its weakness. Outside the course material: Huang et al. (2024) found that without external feedback, LLMs often fail to correct their own reasoning errors, and sometimes turn a correct answer into a wrong one.

## Inference time: many chains, then choose

### Self-consistency

The idea: **if several different reasoning paths independently arrive at the same answer, that answer is more likely to be correct.** So **[[Self-Consistency]]** (X. Wang et al., 2023) generates multiple diverse reasoning paths and selects the most frequent final answer:

1. **Sample** multiple reasoning processes (CoT answers, sampled with randomness so they differ).
2. **Aggregate** them based on the final answer, ignoring how each got there.
3. **Return the most common answer** (majority vote).

$$\hat{a} = \arg\max_{a} \sum_{i=1}^{K} \mathbb{1}[a_i = a]$$

where $a_i$ is the final answer of the $i$-th of $K$ sampled reasoning paths and $\mathbb{1}[\cdot]$ is 1 when its condition holds and 0 otherwise.

> [!example] Self-consistency on the bat and ball (worked here)
> Five sampled chains end in €0.05, €0.10, €0.05, €0.05, €0.10. The vote returns €0.05, three votes to two. A single CoT call could just as well have returned one of the two wrong chains.

**LLM calls: K**, one per sampled path; the vote is ordinary code. It needs answers that can be compared for equality (a number, a choice, a plan), so it fits maths and planning better than free-form text.

### Best-of-N

Best-of-N has the same flavour as self-consistency: **generate multiple alternatives**. The difference is the selection: **evaluate the alternatives and choose the best answer**, instead of the most common one.

1. **Sample** multiple ($N$) reasoning processes.
2. **Score** the generated outputs with a **reward model** (a **verifier**).
3. **Choose** the best answer based on the scores.

$$\hat{y} = y_{i^*}, \qquad i^* = \arg\max_{i} \, r(x, y_i)$$

where $x$ is the question, $y_i$ the $i$-th of $N$ sampled responses and $r$ the verifier's score.

**LLM calls: N** generations, plus **N verifier evaluations** (the reward model, possibly a separate model, has to read each response). The result is capped by the quality of the verifier. In exchange, a verifier can pick a correct minority answer that a majority vote would lose.

## Inference time: search over thoughts

### Tree of thoughts

Self-consistency and best-of-N only judge **finished** answers. **[[Tree of Thoughts]]** (Yao et al., 2023) **explores the reasoning paths directly** and **evaluates intermediate steps**:

- The LLM generates **several possible next steps** (thoughts) from the current partial solution.
- It **evaluates these alternatives**, and the evaluator is also the LLM.
- It **selects promising branches** to continue.
- It can **backtrack** if a branch does not lead to a solution.

Compared with the other styles: IO prompting (plain input-output prompting) maps the input straight to the output; CoT writes one chain of thoughts; self-consistency (CoT-SC) runs several chains independently and votes at the end; tree of thoughts branches at every step, scores the partial chains, prunes the bad ones and follows the good ones down to the output.

Tree of thoughts resembles tree search in games. Worked here: in AlphaGo's [[Monte Carlo Tree Search (MCTS)|guided MCTS]] ([[AGAI-L06a - From Deep MARL to Reasoning#AlphaGo: search guided by two networks|Lecture 6a]]), a policy network proposes promising moves and a value network scores new positions. In tree of thoughts, the LLM as generator plays the policy network's role (proposing next thoughts) and the LLM as evaluator plays the value network's (scoring partial solutions). It is the clearest case of adding System 2 search on top of a System 1 model.

**LLM calls: many:** a generation and an evaluation call for every candidate step, more with backtracking.

### The inference-time methods compared

| Method | Idea | Picks the answer by | LLM calls |
|---|---|---|---|
| Few-shot CoT | worked examples with steps | the one chain | 1 |
| Zero-shot CoT | "Let's think step by step" | the one chain | 1 (Lab 3), 2 (Kojima) |
| Plan-and-solve | plan first, then execute | the one chain | 1 (Lab 3) or 2 |
| Self-refine | feedback, then improve, repeat | last revision | $1 + 2R$ |
| Self-consistency | $K$ diverse chains | majority vote | $K$ |
| Best-of-N | $N$ chains | verifier score | $N$ + $N$ evaluations |
| Tree of thoughts | branch and score each step | search | many |

On a text version of the Coin Game, Lab 3 compared direct prompting with zero-shot CoT, offered few-shot, few-shot CoT, plan-and-solve and self-refine as optional techniques, returned to self-consistency later, and asked for a technique of your own within at most 3 LLM calls per task.

## Training time: changing the weights

### Supervised fine-tuning on reasoning examples

**[[Supervised Fine-Tuning (SFT)]]** to improve reasoning changes the model's parameters based on **high-quality reasoning examples with step-by-step explanations**: questions paired with worked solutions, trained with the usual next-token loss. Where do those examples come from?

- **Human-annotated data**, which is costly.
- **Larger LLMs.** Ho et al. (2023), "Large language models are reasoning teachers", prompt a **large teacher** model with **zero-shot CoT** on a set of questions, collect its **reasoning samples**, and **fine-tune a small student** on them.

```mermaid
flowchart LR
  Q[questions] -->|prompt| T[large teacher]
  T -->|zero-shot CoT| R[reasoning samples]
  R -->|fine-tuning| S[small student]
```

The student learns to reason the way the teacher does, at a fraction of the size, a form of knowledge distillation. (Outside the course material: Ho et al. keep only the samples whose final answer is correct, and with several diverse reasoning samples per question their small students outperform the teacher on several tasks.)

### Reinforcement learning

Instead of giving training examples, **let the model generate solutions, evaluate their quality with a reward system, and optimise the model to produce better solutions.** This is how o1 and DeepSeek-R1 were trained.

**DeepSeek-R1** incentivises the model to **discover** effective reasoning strategies through [[Reinforcement Learning|RL]]. Generation is framed as a **finite-horizon, episodic [[Markov Decision Process|MDP]] with sparse rewards**, the same framing as text generation as RL in [[AGAI-L06a - From Deep MARL to Reasoning#From RL to agentic AI|Lecture 6a]]:

> [!definition] DeepSeek-R1's RL formulation
> The **policy is the language model itself**, $\pi_\theta(a_t \mid s_t)$, where:
> - $\theta$: the LLM's parameters
> - $s_t$: the original question plus the tokens generated so far
> - $a_t$: the next token (the **action space is the token vocabulary**)
> - **reward**: **accuracy + format**

Reading the pieces (worked here): the next state is the current one with the chosen token appended, so transitions are deterministic. An episode is one complete response, ending at the end-of-sequence token or a length limit, so the horizon is finite. The reward arrives only once the response is finished, so it is sparse. (Outside the course material: the **accuracy reward** is a rule-based check, such as whether the final maths answer matches the reference or the code passes its tests, and the **format reward** checks that the reasoning sits between `<think>` tags before the answer.)

How are the weights adjusted? With a [[Policy Gradient Methods|policy gradient]] method, which makes responses with a high reward more likely. Such methods usually compare each response's reward with a **baseline**, the reward the response was expected to get, and push up only what beats it.

> [!definition] GRPO (Group Relative Policy Optimization)
> Similar to [[PPO]], but it **avoids the extra critic** model, which saves computation. A **critic** is a second network, as large as the LLM, trained to predict the expected reward from a state; PPO uses it as the baseline. Instead of training a separate critic, [[GRPO]] **estimates the relative quality of a solution by comparing it with other solutions generated for the same question.**

Outside the course material, the exact comparison (Shao et al., 2024, the DeepSeekMath paper): for each question, sample a group of $G$ responses, score each, and use its standardised score within the group as its advantage (how much better than expected it was):

$$\hat{A}_i = \frac{r_i - \operatorname{mean}(r_1, \dots, r_G)}{\operatorname{std}(r_1, \dots, r_G)}$$

where $r_i$ is the reward of the $i$-th response. The group mean is the baseline: responses better than the group average become more likely, worse ones less likely.

> [!example] One GRPO group (worked here)
> Four sampled answers to one maths question get rewards 1, 0, 0, 1. Mean 0.5, (population) standard deviation 0.5, so the advantages are +1, -1, -1, +1: the two correct chains are reinforced token by token, the two wrong ones pushed down. If all four had been correct, there would be nothing to compare against, so no response would be pushed up or down. This also suggests why **hard** reasoning questions matter: the model must sometimes fail on them for the comparison to carry a signal.

In the RL-only version, DeepSeek-R1-Zero, nobody tells the model how to reason; only outcomes are rewarded. Behaviours that raise the chance of a correct answer, such as checking its own work and reconsidering a step, get reinforced, which is how self-verification and reflection "emerged organically". (Outside the course material: the released DeepSeek-R1 wraps the RL in further stages, cold-start SFT for readability, rejection-sampling SFT and a final RL stage for helpfulness and safety; see [[AGAI-L09 - Agentic Retrieval#DeepSeek-R1: pure RL can teach reasoning|Lecture 9]].)

### Gemma 4 e4b: thinking you can switch off

**Gemma 4 e4b** has about 4.5 billion effective parameters and **configurable thinking modes**, trained by an undisclosed algorithm. Ollama (a tool for running models locally) switches its thinking **on and off at runtime**; Lab 3 turns it off (`think=False`), so the prompting techniques are measured on a model that is not reasoning by itself.

## What is still hard

Challenges of reasoning models:

- **Reliability:** getting the correct answer **systematically**, every time, and not only on a good sample.
- **Sensitivity to the prompt:** small wording changes still change results; prompting is "still magic" (Lab 3 explores this).
- **Better rewards:** how to collect higher-quality rewards, **also at intermediate steps**. An outcome reward says only whether the final answer was right, not which step went wrong. (Outside the course material: reward models that score each step are called process reward models.)
- **Verbosity:** reasoning models are sometimes too verbose; how to balance answer quality against the number of tokens, the cost from the bat-and-ball example.

## What to be able to answer

- What reasoning in an LLM is, and its cost and benefit.
- Scaling laws (power law, diminishing returns) and why they motivate test-time compute; train-time against test-time compute; o1 and DeepSeek-R1's claims.
- Each inference-time method: steps, what it fixes, how it picks the answer, how many LLM calls.
- Self-consistency against best-of-N against tree of thoughts; tree of thoughts and MCTS.
- Reasoning teachers: where SFT examples come from and the distillation pipeline.
- DeepSeek-R1's MDP (state, action, policy, reward), GRPO against PPO, and what emerged.
- The open challenges of reasoning models.

Full model answers are in the exam questions below.

## Exam questions

> [!exam]- (a) What does "reasoning" mean for an LLM, and what is its trade-off? (b) Explain what scaling laws say and why they pushed research towards test-time compute. (c) Distinguish train-time from test-time compute, with one method of each.
> **Key points:** thoughts or steps before the final answer, more tokens for a better answer; loss falls as a predictable power law in model size, data and compute, with diminishing returns; so spend compute at inference as well (in-context learning, test-time scaling); train-time compute: a better model by training (SFT, RL); test-time compute: a better answer at inference (CoT, self-consistency).
>
> (a) An LLM reasons when it generates thoughts or intermediate steps before the final answer, as in solving the bat-and-ball question by writing $x + (x+1) = 1.10$ first. The trade-off: more tokens (cost, latency) for a higher-quality response.
>
> (b) Scaling laws (Kaplan et al., 2020) study how model size, training data and training compute affect performance. Test loss falls as a power law in each, a straight line on log-log axes, so improvements are predictable. But the exponents are small, so returns diminish: each further gain needs a multiple of the previous resources, and ever larger models become very expensive. The question became whether some compute could go to inference as well. In-context learning (Brown et al., 2020) already showed that a large model improves from instructions or examples in its prompt, and Snell et al. (2024) showed that accuracy also scales with test-time compute, in some cases more effectively than scaling parameters.
>
> (c) Train-time compute buys a better model through training, for example supervised fine-tuning on reasoning examples or RL as in DeepSeek-R1. Test-time compute buys a better answer through more computation at inference with the same weights, for example chain-of-thought prompting or self-consistency. OpenAI reports o1 improves with both more RL and more thinking time.

> [!exam]- (a) Describe zero-shot chain-of-thought and how it differs from few-shot chain-of-thought. (b) What limitation of zero-shot CoT does plan-and-solve address, and how? (c) Describe self-refine and give its number of LLM calls.
> **Key points:** few-shot CoT: worked demonstrations in the prompt, 1 call; zero-shot CoT: "Let's think step by step", then answer extraction, 1 call (Lab 3) or 2; step by step doesn't ensure organised reasoning (calculation errors, skipped steps, misunderstanding); plan-and-solve: plan first, then execute, fewer skipped steps; self-refine: answer, feedback, improve, repeat, $1 + 2R$ calls.
>
> (a) Few-shot CoT puts a few demonstrations of worked reasoning in the prompt and the model imitates their step-by-step format (Wei et al., 2022), in one call. Zero-shot CoT uses no examples: it appends "Let's think step by step" to the question (Kojima et al., 2022). In two stages it first generates the reasoning, then feeds the reasoning back with "The answer is" to extract the final answer, so 2 calls (1 if the prompt asks for the answer on a fixed last line).
>
> (b) Asking a model to think step by step does not guarantee it organises its reasoning correctly: it makes calculation errors, skips steps or misunderstands the question. Plan-and-solve first asks the model to develop a plan, splitting the task into subtasks, and then to execute that plan, either in one prompt or as two calls. Because the plan lists every subtask up front, the model is less likely to skip steps.
>
> (c) Self-refine uses the same LLM to improve its answer: generate an initial answer, ask the LLM for feedback on it, ask it to improve the answer using the feedback, and repeat until a stopping condition (a round limit, or feedback with nothing left to fix). With separate feedback and refinement calls that is $1 + 2R$ calls for $R$ rounds; no training or external reward is used.

> [!exam]- (a) Describe self-consistency and best-of-N, and how many LLM calls each needs. (b) What does best-of-N need that self-consistency does not, and when can it pick a better answer? (c) How does tree of thoughts differ from both, and which method from earlier in the course does it resemble?
> **Key points:** self-consistency: diverse chains, majority vote over final answers, $K$ calls; best-of-N: $N$ samples scored by a verifier, $N$ calls plus $N$ evaluations; best-of-N is capped by its verifier but can pick a correct minority answer; tree of thoughts generates, evaluates and prunes intermediate steps, with backtracking; resembles AlphaGo's guided MCTS (proposer as policy network, evaluator as value network), with many more calls.
>
> (a) Self-consistency rests on the idea that if several different reasoning paths independently reach the same answer, it is more likely correct. It samples $K$ diverse chain-of-thought answers, groups them by final answer and returns the most common one: $K$ LLM calls, with the vote done in code. Best-of-N also samples $N$ alternatives, but scores each with a reward model (verifier) and returns the highest-scoring one: $N$ generation calls plus $N$ verifier evaluations.
>
> (b) Best-of-N needs a verifier, and its answers are only as good as the verifier's judgement. In exchange it can select a correct answer that only a minority of samples reached, which a majority vote would discard. Self-consistency needs no extra model but needs comparable final answers.
>
> (c) Both judge only finished answers. Tree of thoughts explores the reasoning paths directly and evaluates intermediate steps: the LLM proposes several possible next steps, the LLM also evaluates them, promising branches are expanded, and the search backtracks from branches that do not lead to a solution. It resembles tree search in games, AlphaGo's guided MCTS: the LLM as generator plays the policy network (proposing moves), the LLM as evaluator the value network (scoring positions). It needs many more LLM calls: a generation and an evaluation call for every candidate step.

> [!exam]- (a) Formulate reasoning training in DeepSeek-R1 as an RL problem: policy, state, action, reward, and type of MDP. (b) How does GRPO differ from PPO? (c) What do the DeepSeek-R1 authors say is needed, and what emerged? (d) Give the alternative of supervised fine-tuning on reasoning examples, and where such examples can come from.
> **Key points:** policy = the LLM, state = question plus tokens so far, action = next token, reward = accuracy + format; finite-horizon, episodic MDP with sparse rewards; GRPO: like PPO without a critic, comparing solutions to the same question; hard questions, a reliable verifier and RL compute, with self-verification and reflection emerging; SFT on step-by-step examples from humans or a large teacher's zero-shot CoT.
>
> (a) The policy is the language model itself, $\pi_\theta(a_t \mid s_t)$, with $\theta$ the LLM's parameters. The state $s_t$ is the original question plus the tokens generated so far; the action $a_t$ is the next token, so the action space is the token vocabulary. The reward combines accuracy (is the final answer correct) and format (is the response in the required format). It is a finite-horizon, episodic MDP: one response is one episode, ending with the final token. Rewards are sparse because they come only at the end.
>
> (b) PPO trains a critic, a second network as large as the LLM that predicts the expected reward from a state, and uses it as the baseline each response is compared against. GRPO, similar to PPO otherwise, avoids the critic to save computation: it samples several solutions to the same question and estimates each one's relative quality by comparing it with the other solutions to the same question. Solutions that compare well become more likely.
>
> (c) The authors name hard reasoning questions, a reliable verifier and sufficient compute for RL. Sophisticated behaviours such as self-verification and reflection seemed to emerge organically during RL training: in the RL-only model (DeepSeek-R1-Zero) they were never demonstrated, only rewarded indirectly because they lead to correct answers.
>
> (d) Supervised fine-tuning changes the parameters using high-quality reasoning examples with step-by-step explanations. Human-annotated examples are costly, so larger LLMs can write them: Ho et al. prompt a large teacher with zero-shot CoT on many questions, collect its reasoning samples and fine-tune a small student on them. The student learns from the teacher's examples, while RL lets the model discover strategies from rewards.

> [!exam]- Name the open challenges of reasoning models.
> **Key points:** reliability: correct answer systematically; sensitive to the prompt, "still magic"; collecting higher-quality rewards, also at intermediate steps; too verbose, balancing quality and number of tokens.
>
> Reasoning models are not yet reliable: they do not get the correct answer systematically. Their results are sensitive to the prompt, so prompting remains partly trial and error. Training them needs better rewards: an outcome reward only says whether the final answer is right, and rewards at intermediate steps would tell the model which step failed. Finally they are sometimes too verbose, and it is open how to balance answer quality against the number of tokens spent.

> [!exam]- Multiple choice (one answer). A self-refine loop generates an initial answer and then runs 3 rounds, each with a separate feedback call and a separate refinement call. How many LLM calls does it make? (A) 3 (B) 4 (C) 6 (D) 7
> **Key points:** D; 1 initial + 2 per round × 3.
>
> **D, 7.** One call for the initial answer plus two calls (feedback, refinement) in each of 3 rounds.

> [!exam]- Multiple choice (one answer). Which technique chooses among sampled answers with a reward model? (A) Self-consistency (B) Best-of-N (C) Zero-shot CoT (D) Plan-and-solve
> **Key points:** B; self-consistency votes, zero-shot CoT and plan-and-solve produce a single chain.
>
> **B.** Best-of-N scores each sample with a verifier and keeps the highest. Self-consistency uses a majority vote; C and D produce one chain and choose nothing.

> [!exam]- Multiple choice (select all that apply). Which of these improve reasoning at inference time, without changing the model's weights? (A) Fine-tuning a small student on a large teacher's reasoning samples (B) Self-consistency (C) Training with GRPO (D) Tree of thoughts
> **Key points:** B and D; A is supervised fine-tuning, C is reinforcement learning, both training time.
>
> **B and D.** Self-consistency and tree of thoughts only change how the model is called and how answers are chosen. A (reasoning teachers) and C (GRPO) update the weights.

> [!exam]- Multiple choice (select all that apply). Which statements about GRPO, as used for DeepSeek-R1, are true? (A) It avoids training a separate critic model (B) It judges a solution by comparing it with other solutions to the same question (C) It requires human-written reasoning traces (D) It is similar to PPO
> **Key points:** A, B and D; C is false: the RL learns from rewards on generated solutions.
>
> **A, B and D.** GRPO is PPO-like, drops the critic, and estimates relative quality within a group of solutions to the same question. It needs only rewards on the model's own generated solutions, so C is false.

> [!exam]- Multiple choice (one answer). In DeepSeek-R1's RL formulation, what is the action space? (A) The set of possible final answers (B) The token vocabulary (C) The set of reasoning strategies (D) The set of training questions
> **Key points:** B; the action is the next token.
>
> **B.** Each action is the next token, so the action space is the vocabulary; a whole response is an episode.

## Flashcards

> [!card]- What counts as reasoning in an LLM?
> Generating thoughts or steps before reaching the final answer.

> [!card]- What does making an LLM reason cost?
> More tokens.

> [!card]- What is System 1 thinking?
> Fast and intuitive: immediate action.

> [!card]- What is System 2 thinking?
> Slow and deliberate, such as search.

> [!card]- Which three resources do scaling laws vary?
> Model size, training data, training compute.

> [!card]- What functional form do Kaplan et al.'s scaling laws take?
> A power law: a straight line on log-log axes.

> [!card]- Why do scaling laws imply diminishing returns?
> The exponent is small, so each fixed gain needs a multiple of the resources.

> [!card]- Why did diminishing returns push research towards test-time compute?
> Ever larger models get very expensive; inference compute is a second budget that also scales.

> [!card]- What is in-context learning (Brown et al., 2020)?
> A large LLM learns a new task from instructions or a few examples in its input.

> [!card]- What did Snell et al. (2024) show about test-time compute?
> Extra computation at test time improves answers, sometimes more than scaling parameters.

> [!card]- In Snell et al.'s results, what beats a plain majority vote?
> Choosing with a verifier.

> [!card]- How do train-time and test-time compute differ?
> Train-time buys a better model; test-time buys a better answer at inference.

> [!card]- According to OpenAI, what does o1's performance improve with?
> More RL (train-time compute) and more thinking time (test-time compute).

> [!card]- What three things do the DeepSeek-R1 authors say unlock reasoning?
> Hard reasoning questions, a reliable verifier, sufficient compute for RL.

> [!card]- Which reasoning behaviours emerged in DeepSeek-R1 during RL?
> Self-verification and reflection.

> [!card]- How does few-shot chain-of-thought prompting work?
> Add a few demonstrations of worked reasoning steps to the prompt.

> [!card]- How does zero-shot CoT differ from few-shot CoT?
> No demonstrations: only an instruction to think step by step.

> [!card]- What phrase triggers zero-shot chain-of-thought (Kojima et al.)?
> "Let's think step by step."

> [!card]- What are the two stages of zero-shot CoT?
> Generate the reasoning; then extract the final answer ("The answer is").

> [!card]- Why does Kojima et al.'s zero-shot CoT use a second call?
> To extract the final answer in a readable form from free reasoning.

> [!card]- What limitation of zero-shot CoT motivates plan-and-solve?
> Thinking step by step doesn't guarantee correctly organised reasoning.

> [!card]- Which three error types of zero-shot CoT motivate plan-and-solve?
> Calculation errors, skipped steps, misunderstanding.

> [!card]- Which zero-shot CoT error does planning first mainly reduce?
> Skipped steps.

> [!card]- Why does writing a plan first reduce skipped steps?
> The plan lists every subtask up front.

> [!card]- What are the two steps of plan-and-solve?
> Develop a plan, then execute it.

> [!card]- How many LLM calls does plan-and-solve take?
> 1 with plan and execution in one prompt (Lab 3); 2 with a separate plan or extraction call.

> [!card]- Why might plan-and-solve use two calls?
> So the plan can be checked before it is executed.

> [!card]- What are the steps of self-refine?
> Initial answer, feedback by the same LLM, improve with the feedback, repeat until stopping.

> [!card]- How many LLM calls does self-refine make with $R$ rounds of separate feedback and refinement?
> $1 + 2R$.

> [!card]- Which model gives the feedback in self-refine?
> The same LLM that wrote the answer.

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

> [!card]- How does best-of-N choose its answer?
> Scores each sample with a reward model (verifier) and keeps the best.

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

> [!card]- In tree of thoughts, who evaluates the candidate thoughts?
> The LLM itself.

> [!card]- Which earlier search method does tree of thoughts resemble?
> AlphaGo's guided Monte Carlo tree search.

> [!card]- In the analogy between tree of thoughts and AlphaGo's MCTS, what plays the policy network?
> The LLM proposing next thoughts.

> [!card]- In the analogy between tree of thoughts and AlphaGo's MCTS, what plays the value network?
> The LLM scoring partial solutions.

> [!card]- Why does tree of thoughts need many LLM calls?
> A generation and an evaluation call for every candidate step, plus backtracking.

> [!card]- What does supervised fine-tuning for reasoning train on?
> High-quality reasoning examples with step-by-step explanations.

> [!card]- What are the two sources of reasoning examples for SFT?
> Human-annotated data (costly) and larger LLMs.

> [!card]- How does the reasoning-teachers method (Ho et al.) work?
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

> [!card]- Why are DeepSeek-R1's rewards sparse?
> The reward comes only once the whole response is finished.

> [!card]- What is a critic in PPO?
> A second network trained to predict the expected reward from a state.

> [!card]- What does GRPO drop compared with PPO?
> The separate critic model.

> [!card]- Why does GRPO drop the critic?
> For an LLM the critic is a second network as large as the model: costly.

> [!card]- How does GRPO estimate the quality of a solution?
> By comparing its reward with other solutions to the same question.

> [!card]- Why does a GRPO group where every answer is correct teach nothing?
> There is nothing to compare against, so no response is pushed up or down.

> [!card]- Why do hard questions matter for GRPO training?
> The model must sometimes fail for the group comparison to carry a signal.

> [!card]- What is special about Gemma 4 e4b's thinking?
> Configurable thinking modes that Ollama can switch on and off at runtime.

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

> [!card]- True or false: scaling laws predict constant returns from more parameters.
> **False.** They predict diminishing marginal returns.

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
- **Background:** best-of-N with a trained verifier goes back to K. Cobbe et al., "Training verifiers to solve math word problems", arXiv:2110.14168 (2021). J. Huang et al., "Large language models cannot self-correct reasoning yet", ICLR 2024. Z. Shao et al., "DeepSeekMath: Pushing the limits of mathematical reasoning in open language models", arXiv:2402.03300 (2024), which introduced GRPO.
