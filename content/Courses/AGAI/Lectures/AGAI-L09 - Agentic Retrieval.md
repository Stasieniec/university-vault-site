---
type: lecture
course: 5204AGAI6Y
week: 5
lecture: 9
date: 2026-11-24
book_sections: []
topics:
  - "[[Retrieval-Augmented Generation]]"
  - "[[Agentic Search]]"
  - "[[SEARCH-R1]]"
  - "[[DeepSeek-R1]]"
  - "[[PPO]]"
  - "[[GRPO]]"
  - "[[ReAct]]"
  - "[[Self-RAG]]"
  - "[[Supervised Fine-Tuning (SFT)]]"
  - "[[Dense Retrieval]]"
  - "[[BM25]]"
status: complete
---

# AGAI-L09: Agentic Retrieval

> [!abstract] In short
> How should a language model decide when to search and what to ask? Retrieval-augmented generation (RAG) retrieves once, at a point a designer chose, so it fails on questions that combine several facts. SEARCH-R1 learns the reason-search-answer loop by reinforcement learning from one reward, a correct final answer, with retrieved text masked out of the loss. With a search engine in the loop, PPO trains more stably than GRPO, and the retriever used in training shapes how the agent learns to search.
>
> A guest lecture by Evangelos Kanoulas (UvA). It feeds the final exam; there is no mock exam question for it yet.

## Why a language model needs retrieval

A [[Large Language Models (LLM)|large language model]] answering from its parameters alone has four problems: it misses **long-tail** (rare) knowledge, its knowledge goes **stale**, its output is hard to **verify** and it hallucinates (states false things fluently), and it is expensive (**cost**). An external datastore can be updated without retraining, and answers can cite the retrieved text so they can be checked.

> [!definition] [[Retrieval-Augmented Generation|Retrieval-augmented generation (RAG)]]
> A language model that uses an external datastore at test time. In its simplest form $y \sim p_\theta\big(\cdot \mid x, \mathcal{R}(x)\big)$.

Here $x$ is the question, $\mathcal{R}(x)$ the passages retrieved for it and $p_\theta$ the language model. A RAG design answers three questions: what the query is and when to retrieve, what to retrieve, and how to use it. The datastore works as an external long-term memory ([[Agent Memory]], Lecture 8) queried at answer time.

Today's RAG is **retrieve, prepend, generate**: passages go in the prompt and the model is unchanged. Retrieval is **hybrid, then rerank**. [[Dense Retrieval]] (matching embedding vectors) captures meaning but misses exact terms such as names and codes, which sparse retrieval with [[BM25]] (term matching) handles. A [[Cross-Encoder]] then reranks the top candidates ([[Neural Reranking]]): it reads query and passage together, which is accurate but too slow for the whole corpus.

Inside the context, two things go wrong:

- **Lost in the middle:** models use the start and end of the context and largely ignore the middle. With the answer passage in the middle, accuracy can fall to the level of giving the model no documents at all.
- **Distractors:** passages similar to the question that do not answer it hurt more than unrelated filler.

So with large context windows the bottleneck moves from *fitting* passages in to *filtering* them.

## Static retrieval fails on multi-hop questions

A **multi-hop** question needs several facts, each found by its own retrieval (a **hop**). "Which EU neighbours of Germany don't use the euro?" needs two lists, intersected in working memory with [[Chain-of-Thought Prompting|chain-of-thought]] reasoning, and one query built from the whole question rarely brings back both. Standard RAG assumes the answer is in the retrieved documents, so it usually fails here. The underlying gap: **who decides when to search?** In RAG a prompt engineer does; Kanoulas wants the model to learn it.

Two families of fixes exist:

- **Adaptive retrieval** decides per question how much to retrieve: by classifying the question's complexity and routing complex ones through several retrieval steps (Adaptive-RAG), or with a learned retrieve token ([[Self-RAG]], trained to emit special tokens that trigger retrieval, on labels from a separate critic model).
- **Iterative or agentic retrieval** interleaves retrieval and reasoning and lets the model decide when to retrieve again ([[SEARCH-R1]]).

Retrieving more often helps. **In-context RALM** prepends fresh passages every few tokens, with no training: passages retrieved for the text so far explain what comes next. But every round costs: generation (the LLM call) dominates the cost per query, and agentic loops multiply it. Reranking often gives the best quality per unit of compute.

| Approach | When it retrieves | How that is set |
|---|---|---|
| Standard RAG | once, before generating | fixed by design |
| In-context RALM | every few tokens | fixed schedule |
| Self-RAG | when it emits a retrieve token | supervised, critic labels |
| SEARCH-R1 | when it writes `<search>` | RL, outcome reward only |

## Prompting, imitating or learning the search loop

The goal ([[Agentic Search]]): reason about what is unknown, search, synthesise, repeat until confident, answer, all learned end to end with no hand-written control flow. There are three ways to get this loop:

1. **Prompt it** ([[ReAct]], Lecture 8): no training; the model follows the loop because the prompt says so.
2. **Imitate it** ([[Supervised Fine-Tuning (SFT)|SFT]]): minimise $-\log \pi_\theta(y^* \mid x)$ on demonstrated trajectories $y^*$. Performance is capped by the demonstrations, and labelled search paths are expensive to scale.
3. **Learn it from outcomes** ([[Reinforcement Learning|RL]]): maximise $\mathbb{E}_{y \sim \pi_\theta}[R(x, y)]$ by trial and error. It needs only a **verifiable outcome reward** (exact match of the final answer) and can discover strategies nobody annotated, such as self-verification.

> [!intuition] Why RL for search
> SFT teaches the **syntax** of calling a search engine. RL teaches its **utility**: when a search is worth the cost, when to reformulate, when the retrieved text is relevant.

## The search agent as an MDP

> [!definition] The reasoning-search [[Markov Decision Process|MDP]]
> - **State:** the prompt + all previous reasoning tokens + all passages retrieved so far.
> - **Action:** the next token: a reasoning token, a `<search>` invocation or an `<answer>`.
> - **Transition:** appending a token is deterministic; after a search the *environment* appends passages the model does not control.
> - **Reward:** sparse, $+1$ for a correct final answer, $0$ otherwise.
> - **Discount $\gamma$:** typically 1 (episodic).

This is text generation as RL ([[AGAI-L06a - From Deep MARL to Reasoning|Lecture 6]], [[AGAI-L07b - Reasoning in LLMs|Lecture 7]]), except that retrieved passages enter the state and part of the transition belongs to the search engine.

## DeepSeek-R1: pure RL can teach reasoning

**R1-Zero** applied [[GRPO]] (a policy-gradient RL method, explained below) with no SFT to a **base** LLM (pretrained on text only; an **instruct** model is also fine-tuned to follow instructions), on tasks with verifiable answers such as maths and code. **Chain-of-thought** reasoning, **self-correction** ("Wait, let me rethink that") and **length scaling** (accuracy and response length growing together) emerged without supervision.

Its outputs were hard to read, so **[[DeepSeek-R1]]** uses four stages:

1. Cold-start SFT on a few thousand examples (readable format, no early divergence).
2. Reasoning RL with GRPO.
3. Rejection-sampling SFT: distil the best RL rollouts back into the model.
4. Alignment RL (helpfulness and safety).

But R1 reasons only from **parametric memory** (its weights): it cannot reach anything after its training cutoff and hallucinates when its knowledge is incomplete. Can the same recipe teach a model *when and how to search*?

## SEARCH-R1: training the ReAct loop

ReAct runs Thought → Action → Observation, driven by a prompt. SEARCH-R1 **trains** the loop: the search engine (over Wikipedia) is part of the RL environment, the reward is outcome-only, and retrieved tokens are masked from the loss. The tags are `<think>` (Thought), `<search>` (Action) and `<information>` (Observation):

```
<think> I need the founder of company X </think>
<search> founder company X </search>
<information> [top-3 passages] </information>
<think> Passage 2 says Alice. I also need the year.
</think>
<search> company X founding year </search>
<information> [passages] </information>
<answer> Alice, in 1998. </answer>
```

A rollout mixes tokens the model writes, from the policy $p_\theta$ (also $\pi_\theta$), with passages the search engine $\mathcal{R}$ returns inside `<information>`. The model reads the passages but never assigns them a probability. $p_\theta(\cdot \mid x; \mathcal{R})$ denotes this interleaved output.

> [!formula] SEARCH-R1 objective
> $$\max_{p_\theta}\; \mathbb{E}_{x \sim \mathcal{D},\, y \sim p_\theta(\cdot \mid x; \mathcal{R})}\big[r_\phi(x, y)\big] - \beta\, \mathbb{D}_{\text{KL}}\big[p_\theta(y \mid x; \mathcal{R}) \,\|\, p_{\text{ref}}(y \mid x; \mathcal{R})\big]$$

- $x \sim \mathcal{D}$: a training question; $y$: a rollout, searching as it goes; $r_\phi(x, y)$: 1 if the final answer exactly matches the gold answer, else 0 (this $\phi$ is unrelated to the value model's $\phi$ below).
- $p_{\text{ref}}$: a frozen copy of the model from before RL. The KL term measures how far the policy has moved from it, at price $\beta$.

In words: favour rollouts ending in a correct answer without forgetting how to write. It is DeepSeek-R1's objective with the search engine in the rollout, optimised with PPO or GRPO.

### Retrieved-token loss masking

If gradients flowed through retrieved tokens, the model would be rewarded or punished for text it did not write, wasting capacity on predicting Wikipedia and destabilising training. An indicator drops those tokens from the loss:

$$\mathcal{L}_{\text{RL}} = -\sum_{t=1}^{T} \underbrace{\mathbb{I}(y_t \in \mathcal{Y}_{\text{model}})}_{1 \text{ if generated, } 0 \text{ if retrieved}} \cdot \log \pi_\theta(y_t \mid x, y_{<t})$$

The mask also applies to the KL term. Gradients then flow only through the model's decisions: when and what to search, and how to use what came back. Self-RAG already masked retrieved passages out of its loss; SEARCH-R1 reuses the idea. Masking was the largest single gain in the ablations, strongest on multi-hop questions; without it a 3B model's training reward collapsed.

### Rollout, template and reward

```pseudo
Algorithm: SEARCH-R1 rollout
(budget B = 4 turns, top-3 passages per search)
───────────────────────────────────────────────
y ← ∅ ; b ← 0
while b < B:
  generate from p_θ until </search>, </answer>
    or <eos>
  if a <search> query was written:
    append <information> R(query) </information>
  else if an <answer> was written:
    return y
  else:                       // malformed output
    append "Let me rethink."
  b ← b + 1
return y      // no <answer> within budget: reward 0
```

The budget stops endless search loops while still allowing multi-hop reasoning (a [[Tool Calling|tool-calling]] loop with one tool). The template prescribes only the tags; reasoning content and search strategy are left for RL. The reward is binary exact match, $r_\phi = \text{EM}(a_{\text{pred}}, a_{\text{gold}}) \in \{0, 1\}$, with no process rewards (rewards for intermediate steps such as individual queries) and no format penalty. From this alone the model learns the tags, **query reformulation** after a failed search, and **self-verification** by an extra retrieval.

## PPO and GRPO with a search engine

Both are policy-gradient methods. [[REINFORCE]] moves the probability of every token of an output up or down with the whole output's reward $R$. Subtracting a [[Baseline]] $b$ gives the advantage $A = R - b$ (better or worse than expected), which lowers the variance of the updates without biasing them; in [[Advantage Actor-Critic (A2C)|A2C]] a learned critic supplies $b$. REINFORCE is on-policy: it throws away each batch of rollouts after one update, wasteful when a batch takes minutes to generate. PPO reuses the batch with an [[Importance Sampling|importance-sampling]] ratio and keeps steps safe by clipping. For each token the model wrote, it maximises the following, averaged over those tokens (retrieved tokens are masked):

> [!formula] PPO in SEARCH-R1
> $$\min\Big(r_t A_t,\; \text{clip}\big(r_t, 1-\epsilon, 1+\epsilon\big) A_t\Big), \qquad r_t = \frac{p_\theta(y_t \mid x, y_{<t}; \mathcal{R})}{p_{\text{old}}(y_t \mid x, y_{<t}; \mathcal{R})}$$

- **Ratio $r_t$:** how much likelier token $y_t$ is now than under $p_{\text{old}}$, the snapshot that generated the rollout.
- **Advantage $A_t$:** a second LLM, the value model $V_\phi(s_t)$, predicts the final reward from the context so far. With the reward only at the end ([[Generalized Advantage Estimation]] with $\gamma = \lambda = 1$; this $\lambda$ is unrelated to the reward weights $\lambda_f, \lambda_r$ below), $A_t = R - V_\phi(s_t)$, where $R$ is the exact-match score combined with the KL penalty. Because $s_t$ contains the retrieved passages, $V_\phi$ knows whether the search went well.
- **Clip and min:** with $\epsilon = 0.2$, once a token's probability has moved 20% in the advantage's direction, pushing further gains nothing, so one batch moves the policy only a little.

PPO holds four model copies: policy, value model, reference and rollout snapshot.

[[GRPO]] is PPO without the value model. It samples a group of $G$ rollouts of the same question ($G = 5$ here) and uses the group as the baseline:

$$\hat{A}_{i,t} = \frac{r_i - \text{mean}(\{r_j\})}{\text{std}(\{r_j\})}$$

Every token of rollout $i$ gets the same advantage, in the same clipped, masked loss. PPO folds the KL penalty into the reward before computing the advantage; GRPO subtracts it explicitly in the loss. GRPO needs three copies (less memory) and no value-model warm-up. But its baseline is one number per question, the same for every token, and blind to what was retrieved.

## SEARCH-R1 against baselines, and how training behaves

**Main results.** SEARCH-R1 beats every baseline on average, in-domain and out-of-domain (unseen datasets), so it is not overfitting. SFT and R1-style RL without search both trail untrained plain RAG: access to retrieval matters more than training without it.

**Base against instruct.** Instruct models start with higher training reward, since they already follow instructions, and converge faster, but end level with base models in training reward; on the 7B test results the base model came out ahead. Base models often write better queries, which Kanoulas puts down to their broader, less filtered world knowledge.

**PPO against GRPO.** GRPO converges faster, since PPO's value model needs warm-up, but its reward collapses in long runs while PPO stays stable. Final rewards are comparable, so PPO is preferred; the follow-up study below credits its lower variance and more stable policy updates. Kanoulas' own hypothesis: rollouts of one question retrieve different evidence, so a higher reward may mean better reasoning or luckier evidence. GRPO's group mean never sees the passages to tell them apart; PPO's $V_\phi(s_t)$ does. Larger groups converge faster but collapse; a group of 1 (plain REINFORCE) is slowest but stable.

**Training dynamics.** Response length first drops as the model sheds filler and adapts to the tags, then grows with reward as the model searches more. Unconstrained, it over-searches simple questions (the **search explosion**). In SEARCH-R1 the budget $B$ and the KL penalty cap this; the format reward (below) also helps.

**Passages per search.** Top-1 trains stably but has low recall (the share of relevant passages retrieved). Top-5 converges fastest, then reward declines: too much noisy context, the distractor problem again. Top-3 balances recall against precision (the share of retrieved passages that are relevant) and tests best.

## Rewards, backbone, retriever and data

A follow-up empirical study varies the reward, the backbone, the search engine and the amount of data.

**Format reward.** Partial credit for following the tag structure:

$$r_\phi(x, y) = \begin{cases} 1 & \text{correct answer, correct format} \\ 1 - \lambda_f & \text{correct answer, wrong format} \\ \lambda_f & \text{wrong answer, correct format} \\ 0 & \text{wrong answer, wrong format} \end{cases}$$

A larger $\lambda_f$ speeds convergence by steering the model to well-formed tags early, but too large and the model fits format over content, so a moderate value scores best. It helps base models most, since they lack instruction-following habits.

**Intermediate retrieval reward.** For a wrong answer in the correct format, give $\lambda_f + \lambda_r$ instead of $\lambda_f$ if the retrieved documents contain the gold answer. It raises *training* reward but lowers the *final* score in almost all settings: because it is paid when the answer is wrong, the agent can collect it by retrieving the answer without answering correctly. The outcome reward already suffices, and the extra reward pushes trajectories towards forced retrievals over flexible multi-step reasoning. The study recommends outcome plus format reward, without intermediate rewards.

**Backbone.** A reasoning-specialised model (DeepSeek-R1-Distill) trains worse than a general-purpose one: its weak instruction following means it barely learns the `<search>` format early. With GRPO it collapses: with no correct answers every rollout scores 0, the standard deviation is 0 (implementations add a small constant), every advantage is 0 and nothing is learned. With PPO it recovers slowly; the study says only that the value function gives stability before the model has learned to search. So start from a general-purpose base model. Larger models help, with diminishing returns, since a search agent leans on external knowledge.

**Search engine.** The training retriever shapes the agent's habits:

- **Random noise:** it learns search is useless and answers from memory.
- **BM25:** it becomes a *verbose searcher*, issuing many queries to make up for poor precision.
- **E5** (a dense embedding model): it becomes an *efficient searcher*, with few precise queries and the best results.

Exact dense search beats [[Approximate Nearest Neighbor|approximate nearest-neighbour]] search, which is faster but can miss some of the closest passages. Kanoulas sees the retriever as part of the agent's loop: a weak one can neutralise a well-trained policy. At inference the learned *strategy* transfers: a BM25-trained agent works well with E5 or Google Search, so a stronger retriever at deployment is a free gain. Recipe: train with exact dense retrieval, deploy the strongest retriever.

**Data.** One training question gives no search behaviour (PPO) or collapse (GRPO); ten give unstable training; about **100** give stable search behaviour; more adds multi-hop and out-of-domain performance, with diminishing returns. Pure reasoning RL can work with tiny datasets, but a search agent must learn to reason *and* use a tool, interleaved, which takes more.

## When to use RAG and when agentic search

| | Traditional RAG | Agentic search (RL) |
|---|---|---|
| Retrieval logic | fixed hops, by prompt | learned policy |
| Query | input verbatim | reasoned, dynamic |
| Multi-hop | hard-coded loops | emergent, adaptive |
| Error correction | none or hard-coded | emergent |
| Backbone | instruct LLM | RL-tuned base LLM |
| Reward | none | verifiable outcome |

Kanoulas calls RAG (or a plain LLM) "System 1" and agentic search "System 2" (outside the course: Kahneman's terms for fast and slow thinking). RAG suits low-latency, single-hop, cost-sensitive lookups; agentic search suits multi-hop, medical, legal and technical questions where accuracy matters more than latency. A lightweight router can choose between them. Agentic search trades inference compute for accuracy ([[Test-Time Compute Scaling]]): performance also scales with inference compute (thinking tokens, search calls), so the bottleneck moves from training data to the inference budget.

## From ranking documents to ranking agents

Kanoulas expects an ecosystem of many **knowledge agents**, each with its own knowledge base, retriever and LLM, and a **user agent** that answers questions by consulting them, weighing each one's expertise against cost and latency. The retrieval question changes from which documents to read to **which agents to ask**.

**Knowledge agent ranking**: given a question and $M$ knowledge agents, rank the agents by how well each would answer. The TREC **Million LLM track** (a shared evaluation task) studies this, calling the agents **experts**: each searches one domain of Wikipedia, and a shared generator answers only from retrieved evidence or says "I don't know". Systems must infer expertise mostly from experts' answers without gold answers, and rankings are scored by [[NDCG|nDCG@10]] (a ranking score over the top 10 that rewards highly relevant items near the top).

Proposed for the next edition (not final): consulting costs (submit a ranking plus a cutoff, and pay for every expert above it), and judging experts as a complementary set. The individually best experts need not form the best set: collective coverage is rewarded and redundancy penalised.

## Where search agents and retrievers go next

In SEARCH-R1 the retriever never learns and never sees the agent's reasoning. Two directions follow: a retriever that collaborates, such as **trajectory-aware retrieval** (conditioning on the whole trajectory: task, earlier queries, evidence, failed attempts); and retrieval as a skill of the agent, such as using evidence already in context, which reasoning models can lose after many steps (**lost in thought**), and choosing where to retrieve from (**source-aware routing**). The open question: can the user agent's policy of whom to ask and when to stop paying be learned from outcome rewards, the way SEARCH-R1 learned when to search?

## What to be able to answer

- The problems of a parametric-only LLM, what RAG is, and what goes wrong inside the context.
- Why static RAG fails on multi-hop questions; how RAG, in-context RALM, Self-RAG and SEARCH-R1 decide when to retrieve.
- Prompting against SFT against RL for the search loop; what DeepSeek-R1 showed and lacked.
- The search-agent MDP, SEARCH-R1's objective, loss masking, rollout and reward.
- PPO against GRPO with search: advantage, KL placement, stability.
- The follow-up study on format and retrieval rewards, backbone, retriever and data.
- When to use RAG and when agentic search; knowledge agent ranking.

## Exam questions

> [!exam]- (a) Give the four problems of an LLM that answers from its parameters alone and what an external datastore offers. (b) Why does standard RAG fail on "Which EU neighbours of Germany don't use the euro?" (c) Compare how standard RAG, in-context RALM, Self-RAG and SEARCH-R1 decide when to retrieve.
> **Key points:** long tail, staleness, verification, cost; a datastore is updatable and citable; the question needs two lists intersected, and one retrieval rarely brings back both; RAG once by design, RALM on a fixed schedule, Self-RAG via a critic-labelled retrieve token, SEARCH-R1 via `<search>` learned by RL.
>
> (a) A parametric-only LLM misses long-tail knowledge; its knowledge goes stale and is hard to update; its output is hard to verify and it hallucinates; and it is expensive. A datastore can be updated without retraining, and answers can cite the retrieved text so they can be checked.
>
> (b) Standard RAG retrieves once and assumes the answer is in the retrieved documents. No single passage answers this question: the system must retrieve the list of Germany's EU neighbours and the list of euro countries and intersect them in working memory. One retrieval on the whole question rarely brings back both, so single-step RAG fails. The deeper problem is that a prompt engineer, and not the model, decides when to search.
>
> (c) Standard RAG retrieves once before generating, fixed by design. In-context RALM retrieves every few tokens on a fixed schedule, which helps because new passages explain what comes next. Self-RAG retrieves when the model emits a special retrieve token, which it was trained to emit on labels from a separate critic model. SEARCH-R1 retrieves whenever the model writes a `<search>` query, a behaviour learned by reinforcement learning from an outcome reward alone.

> [!exam]- (a) Name three ways to obtain a reason-search-answer loop. (b) Why does SEARCH-R1 use RL instead of SFT? (c) What did R1-Zero show, and what does SEARCH-R1 add to the DeepSeek-R1 recipe?
> **Key points:** prompt, imitate, learn from outcomes; SFT is capped by costly demonstrations and teaches syntax; RL needs only a verifiable reward and teaches utility; R1-Zero: reasoning emerged from outcome rewards alone; SEARCH-R1 puts the search engine in the environment and masks retrieved tokens.
>
> (a) Prompt it, as in ReAct, with no training; imitate it by supervised fine-tuning on demonstrated trajectories; or learn it from outcomes with reinforcement learning, rewarding correct final answers.
>
> (b) SFT minimises $-\log \pi_\theta(y^* \mid x)$ on demonstrations, so it is capped by their quality and needs many labelled search paths, which are expensive to scale. It teaches the syntax of calling a search engine. RL maximises expected reward from the model's own attempts; it needs only a verifiable outcome such as exact match, and it teaches the utility of search: when a search is worth its cost, when to reformulate, when the retrieved text is relevant. It can also discover strategies nobody annotated, such as self-verification.
>
> (c) R1-Zero applied GRPO to a base model with no SFT on tasks with verifiable answers, and chain-of-thought reasoning, self-correction and growing response length emerged from outcome rewards alone. But R1 reasons only from parametric memory, so it hallucinates when its knowledge is missing or outdated. SEARCH-R1 uses the same objective with the search engine as part of the environment, so rollouts interleave reasoning with live retrieval, and adds retrieved-token masking.

> [!exam]- (a) Describe the search agent of SEARCH-R1 as an MDP. (b) Write down its training objective and explain each term. (c) Explain retrieved-token loss masking and why it is needed.
> **Key points:** state includes retrieved passages, actions are tokens, the search engine is part of the transition, sparse reward, $\gamma = 1$; objective: expected exact-match reward minus $\beta$ KL to a frozen reference; masking drops retrieved tokens from the loss and KL; gradients reach only the model's decisions; largest single gain in the ablations.
>
> (a) The state is the prompt plus all previous reasoning tokens plus all passages retrieved so far. An action is the next token: a reasoning token, a `<search>` invocation or an `<answer>`. Appending a token is deterministic, but after a search the environment, the search engine, appends passages the model does not control. The reward is sparse: 1 for a correct final answer, 0 otherwise. The discount is 1, since the task is episodic.
>
> (b) $\max_{p_\theta} \mathbb{E}_{x \sim \mathcal{D}, y \sim p_\theta(\cdot \mid x; \mathcal{R})}[r_\phi(x, y)] - \beta\, \mathbb{D}_{\text{KL}}[p_\theta(y \mid x; \mathcal{R}) \,\|\, p_{\text{ref}}(y \mid x; \mathcal{R})]$. A question $x$ is drawn from the training set; the policy produces a rollout $y$, searching with engine $\mathcal{R}$ as it goes; $r_\phi$ is 1 if the final answer exactly matches the gold answer. The KL term measures how far the policy has moved from a frozen pre-RL copy $p_{\text{ref}}$, and $\beta$ sets the price of moving, so the model chases reward without forgetting how to write.
>
> (c) A rollout contains tokens the model wrote and retrieved tokens it only read. If the loss included retrieved tokens, the model would be rewarded or punished for text it did not write, wasting capacity on predicting Wikipedia and destabilising training. Masking multiplies each token's loss term by an indicator that is 1 for generated tokens and 0 for retrieved ones (also in the KL term), so gradients flow only through the model's decisions: when and what to search and how to use the results. It was the largest single gain in the ablations, and without it a 3B model's training reward collapsed.

> [!exam]- (a) How do PPO and GRPO compute the advantage in SEARCH-R1? (b) How do they compare in training? (c) Why does a reasoning-specialised backbone collapse with GRPO?
> **Key points:** PPO: per-token $A_t = R - V_\phi(s_t)$ from a value model that sees the passages; GRPO: group-normalised reward, the same for every token, no value model; GRPO faster but collapses, PPO stable, similar final reward; R1-Distill gets all-zero rewards early, so GRPO's advantages are all zero.
>
> (a) PPO trains a value model $V_\phi$, a second LLM that reads the context so far, including the retrieved passages, and predicts the final reward. With reward only at the end and $\gamma = \lambda = 1$, the advantage of token $t$ is $A_t = R - V_\phi(s_t)$. GRPO drops the value model: it samples a group of rollouts of the same question and gives every token of rollout $i$ the normalised advantage $(r_i - \text{mean}(r))/\text{std}(r)$. Both use the clipped ratio and average only over model-written tokens. PPO folds the KL penalty into the reward before computing the advantage; GRPO subtracts it explicitly in the loss.
>
> (b) GRPO converges faster because PPO's critic needs warm-up, and it saves memory (three model copies instead of four). But GRPO's reward collapses in long runs, while PPO stays stable; final rewards are comparable, so PPO is preferred. Kanoulas' hypothesis: rollouts of one question retrieve different evidence, and GRPO's group mean cannot tell whether a higher reward came from better reasoning or luckier evidence, while PPO's value model sees the passages.
>
> (c) A reasoning-specialised model such as DeepSeek-R1-Distill follows instructions poorly, so early in training it barely produces well-formed `<search>` calls and gets no correct answers. If every rollout in a group scores 0, each equals the group mean and the standard deviation is 0 (implementations add a small constant), so all advantages are zero and there is no learning signal. With PPO it recovers slowly; the study says only that the value function provides stability before the model has learned to search. The study recommends a general-purpose base model.

> [!exam]- (a) Define the format reward and the intermediate retrieval reward. (b) What did each do to performance, and why? (c) How does the search engine used in training shape the agent, and what happens if you swap retrievers at inference?
> **Key points:** format reward 1, $1-\lambda_f$, $\lambda_f$, 0; retrieval reward adds $\lambda_r$ to wrong answers whose retrieval holds the gold answer; format reward helps, most for base models; retrieval reward raises training reward but lowers test score; noise: no search, BM25: verbose, E5: efficient, and strategies transfer to stronger retrievers.
>
> (a) The format reward gives 1 for a correct answer in the correct format, $1 - \lambda_f$ for a correct answer in the wrong format, $\lambda_f$ for a wrong answer in the correct format, and 0 otherwise. The intermediate retrieval reward gives $\lambda_f + \lambda_r$ instead of $\lambda_f$ when the answer is wrong, the format correct and the retrieved documents contain the gold answer.
>
> (b) The format reward speeds up convergence by steering the model to well-formed search tags early, and helps base models most, since they lack instruction-following habits. A moderate weight works best: too large a $\lambda_f$ makes the model fit format over content. The retrieval reward raises training reward but lowers the final score in almost all settings. It pays even when the answer is wrong, so the agent can collect it by retrieving the gold answer without answering correctly; the outcome reward already suffices, and the extra reward pushes the agent towards forced retrievals instead of flexible multi-step reasoning.
>
> (c) Trained with random noise as its search engine, the agent learns that search is useless and answers from parametric memory. With BM25 it becomes a verbose searcher, issuing many queries to make up for poor precision. With a dense retriever (E5) it becomes an efficient searcher with few precise queries and the best results. At inference the learned strategy transfers: an agent trained with BM25 still works with E5 or Google Search, so a stronger retriever gives an improvement without retraining.

> [!exam]- Multiple choice (select all that apply): Which findings about training search agents with RL were reported?
> **Key points:** (a), (c), (e).
>
> (a) GRPO converges faster than PPO but its reward can collapse in long runs. (b) A reasoning-specialised backbone trains better than a general-purpose one. (c) Adding a format reward helps, especially for base models. (d) Rewarding retrieval of the gold answer improves test performance. (e) A model trained with BM25 still works well with a stronger retriever at inference.
>
> **Answer: (a), (c), (e).** (b) is reversed: the reasoning model barely learns to search and collapses with GRPO. (d) is reversed: the intermediate retrieval reward raises training reward but lowers test performance.

> [!exam]- Multiple choice (one answer): Why did three passages per search beat one and five in SEARCH-R1?
> **Key points:** (a); top-1 misses relevant passages (low recall), top-5 adds noisy context.
>
> (a) One passage often misses the relevant one, five add too much noisy context. (b) Five passages exceed the context window. (c) One passage makes training unstable. (d) Three is the only value the template allows.
>
> **Answer: (a).** Top-1 trains stably but has low recall; top-5 converges fastest, then reward declines because of noisy context (the distractor problem); top-3 balances precision and recall. (c) is reversed: top-1 trains stably.

## Flashcards

> [!card]- Name the four problems of an LLM that answers from its parameters alone.
> Long tail, staleness, verification (hallucination), cost.

> [!card]- What two things does an external datastore offer a language model?
> Updates without retraining, and answers that cite checkable text.

> [!card]- Define retrieval-augmented generation in one line.
> A language model that uses an external datastore at test time: $y \sim p_\theta(\cdot \mid x, \mathcal{R}(x))$.

> [!card]- Why does modern RAG combine dense and sparse retrieval?
> Dense captures meaning but misses exact terms; BM25 handles exact matches.

> [!card]- Why is a cross-encoder used only to rerank a short list?
> Reading query and passage together is accurate but too slow for the whole corpus.

> [!card]- What is the "lost in the middle" effect?
> Models use the start and end of the context well and largely ignore the middle.

> [!card]- Which hurts an LLM more in its context: unrelated filler or passages similar to the question that don't answer it?
> Similar but non-answering passages (distractors).

> [!card]- What assumption of standard RAG breaks on multi-hop questions?
> That the answer is contained in the retrieved documents.

> [!card]- Who decides when to search in standard RAG?
> A prompt engineer, by design.

> [!card]- Why does retrieving again as the text grows help (in-context RALM)?
> New passages, retrieved for the text so far, explain what comes next.

> [!card]- How does Self-RAG learn when to retrieve?
> It is trained to emit retrieve tokens, on labels from a separate critic model.

> [!card]- What are three ways to get a reason-search-answer loop?
> Prompt it (ReAct), imitate it (SFT), learn it from outcomes (RL).

> [!card]- Why is SFT a poor fit for training search agents?
> It needs costly labelled search trajectories and is capped by their quality.

> [!card]- SFT teaches the syntax of calling a search engine. What does RL teach?
> Its utility: when to search, when to reformulate, what is relevant.

> [!card]- In the search-agent MDP, what is the state?
> The prompt, all previous reasoning tokens and all retrieved passages.

> [!card]- What reward does SEARCH-R1 use?
> Binary exact match of the final answer with the gold answer.

> [!card]- What emerged in R1-Zero from outcome rewards alone?
> Chain-of-thought reasoning, self-correction and longer responses with higher accuracy.

> [!card]- What limitation of DeepSeek-R1 motivates SEARCH-R1?
> It reasons only from parametric memory, so it hallucinates missing or outdated facts.

> [!card]- Which ReAct parts do SEARCH-R1's `<think>`, `<search>` and `<information>` tags correspond to?
> Thought, Action, Observation.

> [!card]- What does the KL term in the SEARCH-R1 objective prevent?
> The policy drifting so far from the frozen reference that it forgets how to write.

> [!card]- Why does SEARCH-R1 mask retrieved tokens from the loss?
> The model did not write them; training on them wastes capacity and destabilises learning.

> [!card]- Besides the policy loss, where else is retrieved-token masking applied in SEARCH-R1?
> In the KL divergence term.

> [!card]- Why does SEARCH-R1 cap searches with a budget B?
> To prevent endless search loops while still allowing multi-hop reasoning.

> [!card]- What does SEARCH-R1's training template leave for RL to discover?
> The reasoning content and the search strategy; it prescribes only the tags.

> [!card]- Why subtract a baseline from the reward in policy-gradient training?
> It lowers the variance of the updates without biasing them.

> [!card]- In PPO for SEARCH-R1, why can the value model judge how a search went?
> Its state input includes the retrieved passages.

> [!card]- How does GRPO compute the advantage of a rollout?
> Its reward minus the group mean, divided by the group standard deviation.

> [!card]- Where does the KL penalty go in PPO and in GRPO, in SEARCH-R1?
> PPO folds it into the reward before the advantage; GRPO subtracts it in the loss.

> [!card]- PPO or GRPO: which converges faster in SEARCH-R1?
> GRPO, since PPO's value model needs warm-up.

> [!card]- PPO or GRPO: which trains more stably in SEARCH-R1?
> PPO; GRPO's reward collapses in long runs.

> [!card]- What does Kanoulas hypothesise makes GRPO collapse with search?
> The group mean cannot tell better reasoning from luckier evidence; it never sees the passages.

> [!card]- In SEARCH-R1 training, which converges faster: base or instruct models?
> Instruct models.

> [!card]- Why does Kanoulas think base models often write better search queries than instruct models?
> They have broader, less filtered world knowledge.

> [!card]- Why does response length drop early in SEARCH-R1 training?
> The model sheds filler tokens and adapts to the tag format.

> [!card]- What is the search explosion?
> Over-searching simple questions once RL has taught the model to search more.

> [!card]- Why does top-5 retrieval per search do worse than top-3 in SEARCH-R1 training?
> Too much noisy context; reward declines later in training.

> [!card]- Why does top-1 retrieval per search underperform in SEARCH-R1?
> Low recall: the relevant passage is often not retrieved.

> [!card]- Why does a too-large format reward weight hurt?
> The model fits the format over the content.

> [!card]- Which models gain most from a format reward?
> Base models, which lack instruction-following habits.

> [!card]- Why does the intermediate retrieval reward raise training reward but lower test score?
> It pays wrong answers whose retrieval holds the gold answer, so the agent collects it without answering correctly.

> [!card]- Why does DeepSeek-R1-Distill struggle as a search-agent backbone?
> Weak instruction following: it fails to learn the `<search>` format early.

> [!card]- What does a search agent trained with random-noise retrieval learn?
> To stop searching and answer from parametric memory.

> [!card]- Reverse: an agent issues many queries to make up for poor retrieval precision. Which training retriever produces this?
> BM25, the verbose searcher.

> [!card]- Why do search agents need more RL training data than pure reasoning?
> They must learn reasoning and tool use, interleaved.

> [!card]- In the System 1 and System 2 framing, which is RAG and which agentic search?
> RAG (or a plain LLM) is System 1; agentic search is System 2.

> [!card]- Reverse: given a question and M knowledge agents, rank the agents by how well each would answer. What is this task called?
> Knowledge agent ranking.

> [!card]- When consulting experts has a cost, why isn't the best set just the individually best experts?
> Collective coverage is rewarded and redundancy penalised.

> [!card]- What is "lost in thought"?
> A reasoning model failing to use evidence already in its context after intermediate steps.

> [!card]- True or false: SEARCH-R1 trains with process rewards on each search query.
> **False.** Its reward is outcome-only exact match on the final answer.

> [!card]- True or false: in SEARCH-R1, PPO and GRPO reach comparable final rewards.
> **True.** GRPO is faster but can collapse; final rewards are comparable.

> [!card]- True or false: the SFT baseline outperformed plain RAG in the SEARCH-R1 experiments.
> **False.** SFT scored below plain RAG on average.

> [!card]- True or false: a stronger retriever at inference improves a trained search agent without retraining.
> **True.** The learned search strategy transfers across retrievers.

> [!card]- True or false: in SEARCH-R1, the retriever learns along with the agent.
> **False.** Only the agent learns; the retriever stays fixed.

> [!card]- Multiple selection: which cap the search explosion in SEARCH-R1? (a) budget B (b) KL penalty (c) loss masking (d) more passages per search
> (a), (b).

> [!card]- Multiple selection: which emerge in SEARCH-R1 from the outcome reward alone? (a) correct tag structure (b) query reformulation (c) self-verification (d) a learned retriever
> (a), (b), (c).

> [!card]- Multiple selection: what does GRPO give up compared with PPO in SEARCH-R1? (a) a per-token baseline (b) seeing retrieved evidence in the baseline (c) clipping (d) loss masking
> (a), (b).

## Links

- **Course:** [[AGAI - Overview|Course overview]]
- **Earlier lectures:** [[AGAI-L04 - Deep RL and Intro to Deep MARL]] (REINFORCE, A2C, PPO), [[AGAI-L06a - From Deep MARL to Reasoning]] (LLM generation as RL), [[AGAI-L07b - Reasoning in LLMs]] (reasoning, DeepSeek-R1, GRPO), [[AGAI-L08 - Tools, Memory and Planning]] (memory, tools, ReAct)
- **Concepts:** [[Retrieval-Augmented Generation]], [[Agentic Search]], [[Self-RAG]], [[SEARCH-R1]], [[DeepSeek-R1]], [[ReAct]], [[Chain-of-Thought Prompting]], [[Supervised Fine-Tuning (SFT)]], [[Reinforcement Learning]], [[Markov Decision Process]], [[REINFORCE]], [[Baseline]], [[Advantage Actor-Critic (A2C)]], [[PPO]], [[GRPO]], [[Importance Sampling]], [[Generalized Advantage Estimation]], [[Reward Hacking]], [[Dense Retrieval]], [[BM25]], [[Cross-Encoder]], [[Neural Reranking]], [[Approximate Nearest Neighbor]], [[Query Expansion]], [[NDCG]], [[Maximal Marginal Relevance (MMR)]], [[Agent Memory]], [[Tool Calling]], [[Test-Time Compute Scaling]], [[Scaling Laws]], [[Large Language Models (LLM)]]
- **Source:** Agentic Artificial Intelligence, Lecture 9, Evangelos Kanoulas (UvA), "Agentic Information Retrieval: Reinforcement Learning for Reasoning and Search: DeepSeek-R1 and SEARCH-R1", guest lecture, 24 November 2026 (RAG part adapted from M. Heuss, IR1 lecture on retrieval-augmented generation, UvA, 2026)
- **Works cited:** Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks", NeurIPS 2020. Liu et al., "Lost in the Middle: How Language Models Use Long Contexts" (2024). Ram et al., "In-Context Retrieval-Augmented Language Models" (2023). DeepSeek-AI, "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning" (2025). Jin et al., "SEARCH-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning", COLM 2025. Jin et al., "An Empirical Study on Reinforcement Learning for Reasoning-Search Interleaved LLM Agents" (2025). TREC Million LLM Track (2025, 2026), trec-mllm.github.io. Das et al., "RaDeR: Reasoning-aware Dense Retrieval Models", EMNLP 2025. Whitecross and Rahimi, "RecaLLM: Addressing the Lost-in-Thought Phenomenon with Explicit In-Context Retrieval", CoLM 2026. ACL 2023 tutorial on retrieval-based language models, acl2023-retrieval-lm.github.io.
