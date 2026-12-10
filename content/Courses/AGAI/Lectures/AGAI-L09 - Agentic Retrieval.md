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
> How should a language model decide when to search and what to ask? A retrieval-based language model answers with the help of an external datastore, which can be updated without retraining and lets answers cite their sources. Standard retrieval-augmented generation (RAG) retrieves once, at a point a designer chose, so it fails on questions that combine several facts. SEARCH-R1 (Jin et al., 2025) learns the reason-search-answer loop by reinforcement learning: the search engine is part of the environment, the only reward is whether the final answer exactly matches the correct one, and retrieved text is masked out of the loss.
>
> A guest lecture by Evangelos Kanoulas (UvA). The final asks 2 multiple-choice questions on RAG, from its first three parts: RAG and its limits, DeepSeek-R1, and SEARCH-R1's design. Mock final Q15 (SEARCH-R1's reward) and Q16 (advantages of retrieval-based models) come from here.

## Why a language model needs retrieval

A [[Large Language Models (LLM)|large language model]] that answers from its parameters alone (a **parametric** model: everything it knows is stored in its weights) has four problems:

- **Long tail:** it cannot memorise all rare facts.
- **Staleness:** its knowledge goes out of date and is hard to update.
- **Verification:** its output is hard to check, and it hallucinates (states false things fluently).
- **Cost:** it is large and expensive to train and run.

A **retrieval-based** language model adds a **datastore** (a collection of documents) and a **retriever** that searches it for passages relevant to the question. Its two advantages over a purely parametric model:

- **Updatable knowledge:** the datastore can be updated and expanded without retraining the model.
- **Attribution:** answers can point to the retrieved text, so a reader can check them.

What retrieval does *not* give: a guarantee of correctness. The retriever can miss the right passage, and the model can ignore or misread what it gets (see below). And it does not remove machinery: a separate retriever is needed, since a model cannot "search its own weights".

> [!definition] [[Retrieval-Augmented Generation|Retrieval-augmented generation (RAG)]]
> A language model that uses an external datastore at test time. In its simplest form $y \sim p_\theta\big(\cdot \mid x, \mathcal{R}(x)\big)$.

Here $x$ is the question, $\mathcal{R}(x)$ the passages retrieved for it and $p_\theta$ the language model. The datastore works as an external long-term memory ([[Agent Memory]], Lecture 8) queried at answer time.

Today's RAG is **retrieve, prepend, generate**: the passages go into the prompt and the model itself is not changed, which makes it simple and cheap. Retrieval usually combines [[Dense Retrieval|dense retrieval]] (matching embedding vectors, good at meaning) with [[BM25]] (term matching, good at exact names and codes), then a [[Cross-Encoder|cross-encoder]] reranks the top candidates.

Inside the context, two things go wrong:

- **Lost in the middle:** models use the start and end of the context well and largely ignore the middle.
- **Distractors:** passages similar to the question that do not answer it hurt more than unrelated filler.

So with large context windows the bottleneck moves from *fitting* passages in to *filtering* them.

## Static retrieval fails on multi-hop questions

A **multi-hop** question needs several facts, each found by its own retrieval (a **hop**). "Which EU neighbours of Germany don't use the euro?" needs two lists, intersected in working memory with [[Chain-of-Thought Prompting|chain-of-thought]] reasoning, and one query built from the whole question rarely brings back both. Standard RAG assumes the answer is in the retrieved documents, so it fails here. The underlying gap: **who decides when to search?** In RAG a prompt engineer does; Kanoulas wants the model to learn it.

Two families of fixes exist:

- **Adaptive retrieval** decides per question how much to retrieve: classify how complex the question is and route complex ones through several retrieval steps (Adaptive-RAG), or learn a retrieve token ([[Self-RAG]]).
- **Iterative or agentic retrieval** interleaves retrieval and reasoning and lets the model decide when to retrieve again ([[SEARCH-R1]]).

Retrieving more often helps: **in-context RALM** prepends fresh passages every few tokens, with no training, because passages retrieved for the text so far explain what comes next. But every round costs: the LLM call dominates the cost per query, and an agentic loop makes several of them.

| Approach | When it retrieves | How that is set |
|---|---|---|
| Standard RAG | once, before generating | fixed by design |
| In-context RALM | every few tokens | fixed schedule |
| Self-RAG | when it emits a retrieve token | supervised, critic labels |
| SEARCH-R1 | when it writes `<search>` | RL, outcome reward only |

Self-RAG is trained with ordinary supervised learning to emit special retrieve tokens, on labels produced by a separate critic model. It already masks retrieved passages out of its loss, an idea SEARCH-R1 reuses.

## Prompting, imitating or learning the search loop

The goal ([[Agentic Search]]): reason about what is unknown, search for the missing facts, combine the evidence, repeat until confident, answer, all learned end to end with no hand-written control flow. There are three ways to get this loop:

1. **Prompt it** ([[ReAct]], Lecture 8): no training; the model follows the loop because the prompt says so.
2. **Imitate it** ([[Supervised Fine-Tuning (SFT)|SFT]]): minimise $-\log \pi_\theta(y^* \mid x)$ on demonstrated trajectories $y^*$. Performance is capped by the quality of the demonstrations, and labelled reasoning-and-search paths are expensive to collect at scale.
3. **Learn it from outcomes** ([[Reinforcement Learning|RL]]): maximise $\mathbb{E}_{y \sim \pi_\theta}[R(x, y)]$ by trial and error. It needs only a **verifiable outcome reward** (exact match of the final answer) and can discover strategies nobody annotated, such as self-verification and re-querying.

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

The training methods are the policy gradients of Lecture 4. [[REINFORCE]] makes the tokens of a rewarded output more likely, with high variance. A [[Baseline|baseline]] $b$ turns the reward into an advantage $A = R - b$ (better or worse than expected); in [[Advantage Actor-Critic (A2C)|A2C]] a learned critic supplies $b$. [[PPO]] clips the ratio $\pi_\theta / \pi_{\text{old}}$ so one update cannot move the policy too far.

## DeepSeek-R1: pure RL can teach reasoning

**R1-Zero** applied [[GRPO]] (PPO without the critic, explained below) with no SFT to a **base** LLM (pretrained on text only; an **instruct** model is also fine-tuned to follow instructions), on tasks with verifiable answers such as maths and code. Without any explicit supervision, **chain-of-thought** reasoning, **self-correction** ("Wait, let me rethink that") and **length scaling** (accuracy and response length growing together) emerged.

Its outputs were hard to read, so **[[DeepSeek-R1]]** uses four stages: cold-start SFT on a few thousand examples (readable format), reasoning RL with GRPO, rejection-sampling SFT (distil the best RL rollouts back into the model), and alignment RL (helpfulness and safety).

But R1 reasons only from **parametric memory**: it cannot reach anything after its training cutoff and hallucinates when its knowledge is incomplete. Can the same recipe teach a model *when and how to search*?

## SEARCH-R1: training the ReAct loop

ReAct runs Thought → Action → Observation, driven by a prompt. SEARCH-R1 keeps the loop and **trains** it. Its four ingredients:

1. The search engine (a fixed retriever over Wikipedia) is **part of the RL environment**.
2. **Retrieved-token loss masking**, for stable training.
3. **Multi-turn interleaved reasoning and search**: the model may search several times.
4. A **simple outcome reward**: no process supervision and no labelled trajectories. It trains on question-answer pairs only.

The tags are `<think>` (Thought), `<search>` (Action) and `<information>` (Observation):

```
<think> I need the founder of company X </think>
<search> founder company X </search>
<information> [top-3 passages] </information>
<think> Passage 2 says Alice. I also need the year.
</think>
<search> company X founding year </search>
<information> [passages] </information>
<think> Both facts confirmed. </think>
<answer> Alice, in 1998. </answer>
```

The model writes the `<think>`, `<search>` and `<answer>` parts and chooses when to search; the search engine $\mathcal{R}$ fills in each `<information>` block. The model reads the passages but never assigns them a probability. $p_\theta(\cdot \mid x; \mathcal{R})$ denotes this interleaved output.

> [!formula] SEARCH-R1 objective
> $$\max_{p_\theta}\; \mathbb{E}_{x \sim \mathcal{D},\, y \sim p_\theta(\cdot \mid x; \mathcal{R})}\big[r_\phi(x, y)\big] - \beta\, \mathbb{D}_{\text{KL}}\big[p_\theta(y \mid x; \mathcal{R}) \,\|\, p_{\text{ref}}(y \mid x; \mathcal{R})\big]$$

- $x \sim \mathcal{D}$: a training question; $y$: a rollout, searching as it goes; $r_\phi(x, y)$: 1 if the final answer exactly matches the gold answer, else 0.
- $p_{\text{ref}}$: a frozen copy of the model from before RL. The KL term measures how far the policy has moved from it, at price $\beta$.

In words: favour rollouts that end in a correct answer without forgetting how to write. It is DeepSeek-R1's objective with the search engine in the rollout, optimised with PPO or GRPO.

### The reward: outcome only

> [!definition] SEARCH-R1's reward
> A rule-based **outcome reward**: exact match of the final answer with the gold answer, $r_\phi = \text{EM}(a_{\text{pred}}, a_{\text{gold}}) \in \{0, 1\}$.

What it leaves out:

- no **process reward** for individual search queries or retrieved passages;
- no **neural reward model**: the paper avoids training one, following DeepSeek-R1;
- no **human ratings** of the reasoning;
- no **format reward**: the paper found the model followed the tags anyway.

From this reward alone the model learns the tag structure, **query reformulation** after a failed search, and **self-verification** by an extra retrieval. (A follow-up study, Jin et al. 2025, found that adding a format reward helps, most for base models, while extra rewards for retrieving the right passage do not help and often hurt.)

### Retrieved-token loss masking

If gradients flowed through retrieved tokens, the model would be rewarded or punished for text it did not write, wasting capacity on predicting Wikipedia and destabilising training. An indicator drops those tokens from the loss:

$$\mathcal{L}_{\text{RL}} = -\sum_{t=1}^{T} \underbrace{\mathbb{I}(y_t \in \mathcal{Y}_{\text{model}})}_{1 \text{ if generated, } 0 \text{ if retrieved}} \cdot \log \pi_\theta(y_t \mid x, y_{<t})$$

The mask also applies to the KL term. Gradients then flow only through the model's decisions: when and what to search, and how to use what came back. The retrieved passages still sit in the context and shape what the model writes next; they are only excluded from the loss.

### Rollout and template

```pseudo
Algorithm: SEARCH-R1 rollout
(budget B = 4 searches, top-3 passages per search)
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

The budget stops endless search loops while still allowing multi-hop reasoning. This is the [[Tool Calling|tool-calling]] loop of Lecture 8 with one tool, search. The system prompt prescribes only the format (reason in `<think>`, search with `<search>`, answer in `<answer>`); the reasoning content and the search strategy are left for RL to discover.

## PPO and GRPO with a search engine

Both can optimise the objective, with the same clipping and the same mask. They differ in the baseline:

- **PPO** trains a **value model** $V_\phi(s_t)$, a second LLM that reads the context so far and predicts the final reward. The advantage is $A_t = R - V_\phi(s_t)$, per token. Because $s_t$ contains the retrieved passages, the value model already knows whether the search went well.
- **[[GRPO]]** drops the value model. It samples a group of $G$ rollouts of the same question and uses the group as the baseline: $\hat{A}_i = \big(r_i - \text{mean}(r)\big) / \text{std}(r)$. Every token of rollout $i$ gets the same advantage. This saves memory and warm-up time, but the baseline is one number per question, blind to what was retrieved.

## SEARCH-R1 against baselines, and how training behaves

The paper's headline findings:

- SEARCH-R1 clearly beats plain RAG and the other baselines on average, including SFT and R1-style RL without search, on datasets seen in training and on unseen ones, so it is not overfitting.
- It works for base and instruct models. Instruct models start faster; base models end level or ahead and often write better queries.
- **GRPO converges faster, but its reward can collapse in long runs; PPO is slower to start (its value model needs warm-up) but stable.** Final rewards are comparable, so PPO is preferred. Kanoulas' hypothesis: rollouts of one question retrieve different evidence, and GRPO's group mean cannot tell better reasoning from luckier evidence, while PPO's value model sees the passages.
- Loss masking was the largest single gain; without it, training reward could collapse.
- Once RL teaches the model that more search gives more reward, it over-searches simple questions (the **search explosion**). The budget $B$ and the KL penalty cap this. Three passages per search worked better than one (misses the relevant passage) or five (too much noisy context).

## When to use RAG and when agentic search

| | Traditional RAG | Agentic search (RL) |
|---|---|---|
| Retrieval logic | fixed, by prompt | learned policy |
| Query | input verbatim | reasoned, dynamic |
| Multi-hop | hard-coded loops | emergent |
| Error correction | none | emergent |

RAG suits fast, cheap, single-hop lookups. Agentic search suits multi-hop, medical, legal and technical questions where accuracy matters more than latency; it spends more inference compute (thinking tokens, search calls) for accuracy ([[Test-Time Compute Scaling]]). A lightweight router can send each question to one or the other.

## What to be able to answer

- The problems of a parametric-only LLM; advantages of retrieval-based models (updatable datastore, attribution) and what they do not give (correctness, no retriever).
- What goes wrong inside the context; why static RAG fails on multi-hop questions; who decides when to retrieve in RAG, in-context RALM, Self-RAG and SEARCH-R1.
- Prompting against SFT against RL for the search loop; what R1-Zero showed and what R1 lacks.
- The search-agent MDP; SEARCH-R1's loop, tags, objective, outcome reward (and what it leaves out), loss masking, budget and template.
- PPO against GRPO with search, and the paper's headline findings.

## Exam questions

> [!exam]- Mock final Q15: Which reward does Search-R1 use to train the model?
> **Key points:** outcome reward, exact match of the final answer; no process, human or neural reward.
>
> (a) A process reward for every retrieved passage that is relevant. (b) Human ratings of the reasoning between the search calls. (c) An outcome reward: whether the final answer exactly matches the correct answer. (d) A neural reward model that scores the quality of each search query.
>
> **Answer: (c).**
> - (a) False: there is no process reward; only the final answer is scored.
> - (b) False: no human labels or ratings are used; the reward is a rule.
> - (c) True: a rule-based exact match of the final answer, 1 or 0.
> - (d) False: the paper avoids neural reward models, following DeepSeek-R1.

> [!exam]- Mock final Q16: Which are advantages of retrieval-based language models over purely parametric ones?
> **Key points:** attribution to sources; knowledge updated through the datastore; no correctness guarantee; a retriever is needed.
>
> (a) Answers can point to the retrieved sources, which helps to verify them. (b) No retriever is needed, because the model searches its own weights. (c) Knowledge can be updated by changing the datastore, without retraining the model. (d) Retrieval guarantees that the answer is correct.
>
> **Answer: (a), (c).**
> - (a) True: answers can cite the retrieved text, so they can be checked.
> - (b) False: a retrieval-based model needs a retriever over an external datastore.
> - (c) True: the datastore can be updated and expanded without retraining.
> - (d) False: the retriever can miss the answer and the model can misuse passages.

> [!exam]- Multiple choice (select all that apply): which statements about SEARCH-R1's training are correct?
> **Key points:** model decides when to search; retrieved tokens masked; budget on searches; retriever fixed; no demonstrations.
>
> (a) The model decides when to search by writing a query in `<search>` tags, and the passages are appended in `<information>` tags. (b) Retrieved tokens are masked from the loss, so gradients flow only through tokens the model wrote. (c) The retriever is fine-tuned together with the policy. (d) The model is first fine-tuned on human-written search trajectories. (e) A budget limits the number of searches per question.
>
> **Answer: (a), (b), (e).**
> - (c) False: the retriever stays fixed; only the policy learns.
> - (d) False: SEARCH-R1 trains on question-answer pairs with an outcome reward only.

> [!exam]- Multiple choice (one answer): a model is trained to emit a special token that triggers retrieval, on labels produced by a separate critic model. Which approach is this?
> **Key points:** a learned retrieve token from critic labels is Self-RAG.
>
> (a) Standard RAG (b) In-context RALM (c) Self-RAG (d) SEARCH-R1
>
> **Answer: (c).**
> - (a) Standard RAG retrieves once before generating, fixed by design.
> - (b) In-context RALM retrieves every few tokens on a fixed schedule.
> - (c) Self-RAG learns its retrieve token by supervised training on critic labels.
> - (d) SEARCH-R1 learns when to write `<search>` by RL from an outcome reward.

> [!exam]- Multiple choice (one answer): why does standard RAG often fail on "Which EU neighbours of Germany don't use the euro?"
> **Key points:** multi-hop: two lists must be retrieved and intersected; one retrieval rarely returns both.
>
> (a) The question contains exact names that retrieval cannot match. (b) The answer needs two lists combined, and one retrieval on the whole question rarely returns both. (c) The retrieved passages do not fit in the context window. (d) The language model was not fine-tuned on the datastore.
>
> **Answer: (b).**
> - (a) False: hybrid retrieval with BM25 handles exact names.
> - (c) False: context windows fit many passages; one retrieval step is the problem.
> - (d) False: RAG works with an unchanged model.

> [!exam]- Multiple choice (select all that apply): which statements about obtaining a reason-search-answer loop are correct?
> **Key points:** prompting needs no training; SFT capped by demonstrations; RL needs only a verifiable reward; RL teaches utility.
>
> (a) Prompting it, as in ReAct, needs no training. (b) SFT is capped by the quality of the demonstrated trajectories. (c) RL needs labelled reasoning-and-search trajectories for every question. (d) RL needs only a verifiable outcome reward, such as exact match of the final answer. (e) SFT teaches when a search is worth its cost; RL teaches only the tag syntax.
>
> **Answer: (a), (b), (d).**
> - (c) False: needing demonstrations is SFT's drawback; RL learns from outcomes.
> - (e) False: reversed. SFT teaches the syntax, RL the utility.

> [!exam]- Multiple choice (select all that apply): which statements about PPO and GRPO when training SEARCH-R1 are correct?
> **Key points:** GRPO has no value model; GRPO faster but can collapse; PPO stable; comparable final reward; PPO's value model sees passages.
>
> (a) GRPO needs no value model; the group of rollouts is the baseline. (b) GRPO converged faster, but its reward could collapse in long runs. (c) PPO reached a much higher final reward than GRPO. (d) GRPO's baseline reads the retrieved passages of each rollout.
>
> **Answer: (a), (b).**
> - (c) False: final rewards were comparable; PPO is preferred for its stability.
> - (d) False: GRPO's baseline is one number per question; PPO's value model reads the passages.

> [!exam]- Multiple choice (select all that apply): which statements about R1-Zero and DeepSeek-R1 are correct?
> **Key points:** R1-Zero: GRPO on a base model, no SFT; reasoning and self-correction emerged; R1 has no access to new facts.
>
> (a) R1-Zero applied GRPO to a base model without any SFT. (b) Chain-of-thought and self-correction emerged from outcome rewards alone. (c) DeepSeek-R1 can look up facts from after its training cutoff. (d) R1-Zero was trained on human-labelled chains of thought.
>
> **Answer: (a), (b).**
> - (c) False: R1 reasons only from parametric memory, which motivates SEARCH-R1.
> - (d) False: no labelled chains of thought; the reasoning emerged.

## Flashcards

> [!card]- Name the four problems of an LLM that answers from its parameters alone.
> Long tail, staleness, verification (hallucination), cost.

> [!card]- What two advantages does a retrieval-based language model have over a parametric one?
> Knowledge updated via the datastore without retraining; answers cite checkable sources.

> [!card]- What does a retrieval-based language model need that a parametric one does not?
> A retriever over an external datastore.

> [!card]- Why does retrieval not guarantee a correct answer?
> The retriever can miss the passage, and the model can misuse what it reads.

> [!card]- Define retrieval-augmented generation in one line.
> A language model that uses an external datastore at test time.

> [!card]- In retrieve-prepend-generate RAG, what happens to the language model's weights?
> Nothing: passages go into the prompt and the model is unchanged.

> [!card]- What is the "lost in the middle" effect?
> Models use the start and end of the context well and largely ignore the middle.

> [!card]- Which hurts an LLM more in its context: unrelated filler or similar passages that don't answer the question?
> Similar but non-answering passages (distractors).

> [!card]- Why does standard RAG fail on multi-hop questions?
> It retrieves once; the facts needed rarely come back from one query.

> [!card]- Who decides when to search in standard RAG?
> A prompt engineer, by design.

> [!card]- Reverse: retrieves when the model emits a retrieve token, learned from critic-model labels. Which approach?
> Self-RAG.

> [!card]- How does SEARCH-R1 decide when to retrieve?
> The model writes a `<search>` query when it chooses, a behaviour learned by RL.

> [!card]- Why do agentic retrieval loops cost more than single-step RAG?
> Each round adds an LLM call, and LLM calls dominate the cost.

> [!card]- What are three ways to get a reason-search-answer loop?
> Prompt it (ReAct), imitate it (SFT), learn it from outcomes (RL).

> [!card]- Why is SFT a poor fit for training search agents?
> It needs costly labelled search trajectories and is capped by their quality.

> [!card]- SFT teaches the syntax of calling a search engine. What does RL teach?
> Its utility: when to search, when to reformulate, what is relevant.

> [!card]- In the search-agent MDP, what is the state?
> The prompt, all previous reasoning tokens and all retrieved passages.

> [!card]- In the search-agent MDP, which part of the transition does the model not control?
> The passages the search engine appends after a search.

> [!card]- What emerged in R1-Zero from outcome rewards alone?
> Chain-of-thought reasoning, self-correction, and longer responses with higher accuracy.

> [!card]- What limitation of DeepSeek-R1 motivates SEARCH-R1?
> It reasons only from parametric memory, so it hallucinates missing or outdated facts.

> [!card]- Which ReAct parts do SEARCH-R1's `<think>`, `<search>` and `<information>` tags correspond to?
> Thought, Action, Observation.

> [!card]- What reward does SEARCH-R1 use?
> A rule-based outcome reward: exact match of the final answer, 1 or 0.

> [!card]- Does SEARCH-R1 use a neural reward model?
> No. It uses a rule (exact match), following DeepSeek-R1.

> [!card]- What does SEARCH-R1 train on: labelled search trajectories or question-answer pairs?
> Question-answer pairs only.

> [!card]- What does the KL term in the SEARCH-R1 objective prevent?
> The policy drifting so far from the frozen reference that it forgets how to write.

> [!card]- Why does SEARCH-R1 mask retrieved tokens from the loss?
> The model did not write them; training on them wastes capacity and destabilises learning.

> [!card]- With loss masking, do retrieved passages still influence what the model writes?
> Yes: they stay in the context; they only get no gradient.

> [!card]- Why does SEARCH-R1 cap searches with a budget B?
> To stop endless search loops while still allowing multi-hop reasoning.

> [!card]- What does SEARCH-R1's training template prescribe, and what does it leave to RL?
> Only the tag format; reasoning content and search strategy are learned.

> [!card]- In SEARCH-R1, why can PPO's baseline judge how a search went while GRPO's cannot?
> PPO's value model reads the retrieved passages; GRPO's group mean does not.

> [!card]- PPO or GRPO: which converged faster in SEARCH-R1, and which was more stable?
> GRPO faster; PPO stable, since GRPO's reward can collapse.

> [!card]- When is plain RAG the better choice over agentic search?
> Fast, cheap, single-hop lookups where latency matters.

> [!card]- True or false: SEARCH-R1 gives a process reward for each relevant retrieved passage.
> **False.** Only the final answer is scored, by exact match.

> [!card]- True or false: SEARCH-R1's reward uses human ratings of the reasoning.
> **False.** The reward is a rule: exact match of the final answer.

> [!card]- True or false: retrieval guarantees that a retrieval-based model's answer is correct.
> **False.** Retrieval can miss or distract; correctness is not guaranteed.

> [!card]- True or false: a retrieval-based model's knowledge can be updated without retraining.
> **True.** Change or expand the datastore instead.

> [!card]- True or false: in SEARCH-R1, the retriever is trained along with the agent.
> **False.** The retriever stays fixed; only the policy learns.

> [!card]- True or false: in SEARCH-R1, retrieved tokens are masked from the KL term as well as the policy loss.
> **True.** The mask applies to both.

> [!card]- Multiple selection: which does SEARCH-R1's reward include? (a) exact match of the final answer (b) a score per search query (c) human ratings (d) a neural reward model
> (a) only.

> [!card]- Multiple selection: which emerge in SEARCH-R1 from the outcome reward alone? (a) correct tag structure (b) query reformulation (c) self-verification (d) a better retriever
> (a), (b), (c).

> [!card]- Multiple selection: advantages of retrieval-based over parametric LMs? (a) cite sources (b) no retriever needed (c) update via datastore (d) guaranteed correctness
> (a), (c).

## Links

- **Course:** [[AGAI - Overview|Course overview]]
- **Earlier lectures:** [[AGAI-L04 - Deep RL and Intro to Deep MARL]] (REINFORCE, A2C, PPO), [[AGAI-L06a - From Deep MARL to Reasoning]] (LLM generation as RL), [[AGAI-L07b - Reasoning in LLMs]] (reasoning, DeepSeek-R1, GRPO), [[AGAI-L08 - Tools, Memory and Planning]] (memory, tools, ReAct)
- **Concepts:** [[Retrieval-Augmented Generation]], [[Agentic Search]], [[Self-RAG]], [[SEARCH-R1]], [[DeepSeek-R1]], [[ReAct]], [[Chain-of-Thought Prompting]], [[Supervised Fine-Tuning (SFT)]], [[Reinforcement Learning]], [[Markov Decision Process]], [[REINFORCE]], [[Baseline]], [[Advantage Actor-Critic (A2C)]], [[PPO]], [[GRPO]], [[Reward Hacking]], [[Dense Retrieval]], [[BM25]], [[Cross-Encoder]], [[Neural Reranking]], [[Agent Memory]], [[Tool Calling]], [[Test-Time Compute Scaling]], [[Large Language Models (LLM)]]
- **Source:** Agentic Artificial Intelligence, Lecture 9, Evangelos Kanoulas (UvA), "Agentic Information Retrieval: Reinforcement Learning for Reasoning and Search: DeepSeek-R1 and SEARCH-R1", guest lecture, 24 November 2026; deck as re-uploaded 9 December 2026 (RAG part adapted from M. Heuss, IR1 lecture on retrieval-augmented generation, UvA, 2026)
- **Works cited:** Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks", NeurIPS 2020. Liu et al., "Lost in the Middle: How Language Models Use Long Contexts" (2024). Ram et al., "In-Context Retrieval-Augmented Language Models" (2023). DeepSeek-AI, "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning" (2025). Jin et al., "SEARCH-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning", COLM 2025 (arXiv 2503.09516). Jin et al., "An Empirical Study on Reinforcement Learning for Reasoning-Search Interleaved LLM Agents" (2025). ACL 2023 tutorial on retrieval-based language models, acl2023-retrieval-lm.github.io.
