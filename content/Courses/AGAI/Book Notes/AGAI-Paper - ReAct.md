---
type: book-chapter
course: 5204AGAI6Y
book: "Yao, Zhao, Yu, Du, Shafran, Narasimhan and Cao, ReAct: Synergizing Reasoning and Acting in Language Models (ICLR 2023)"
sections: ["1 Introduction", "2 ReAct", "3 Knowledge-intensive reasoning tasks", "4 Decision making tasks", "6 Conclusion", "Appendix A, C, E"]
topics:
  - "[[ReAct]]"
  - "[[Chain-of-Thought Prompting]]"
  - "[[Self-Consistency]]"
  - "[[In-Context Learning]]"
  - "[[LLM Agent]]"
status: complete
---

# AGAI-Paper: ReAct

> [!abstract] In short
> Can a language model both reason and act, and does doing both beat doing either alone? Yao et al. let the model write two kinds of text in one stream: **actions**, which a tool or environment executes and answers with an observation, and **thoughts**, free-text reasoning that changes nothing outside the model but is added to its context. Prompted with a handful of human-written Thought/Action/Observation examples, a frozen language model answers Wikipedia questions with far fewer hallucinations than chain-of-thought, and beats agents trained by imitation and reinforcement learning on a text game and a web shop. The price is rigidity: ReAct makes more reasoning errors than chain-of-thought, gets derailed by bad search results and can loop.
>
> [[AGAI-L08 - Tools, Memory and Planning|Lecture 8]] and [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems|Lecture 10]] run the loop on a HotpotQA question about the author of *Seven Brief Lessons on Physics* (Carlo Rovelli) and give the 2023-style implementation. This note adds the paper's own opening example, the formal setup, the baselines and results, the failure analysis and the fine-tuning finding.

## The problem: reasoning without acting, acting without reasoning

In 2022 two lines of work ran separately. [[Chain-of-Thought Prompting]] (CoT) gets a [[Large Language Models (LLM)|large language model]] to write out intermediate steps before answering, which helps on arithmetic, commonsense and symbolic problems. But the reasoning is a closed box: the model works only from what is stored in its parameters, so it cannot check or update a fact. Yao et al. name two consequences: **fact hallucination** (fluently stating made-up facts) and **error propagation** (one wrong step carries through the rest of the chain).

The other line used language models to choose actions in interactive environments (robots, web browsing, text games). These agents act, but, according to the paper, they do not reason abstractly about high-level goals or keep a working memory to support acting; the one partial exception is Inner Monologue (below), whose verbal feedback restates facts about the current state.

People mix the two: while cooking you reason in words ("no salt, so use soy sauce") and act to answer what the reasoning raised (open the fridge to see what you can make). ReAct tests whether this helps a language model: reason to decide how to act, and act to get information to reason with.

## The method: thoughts are actions that do not touch the world

The paper frames the model as an agent. At step $t$ it receives an observation $o_t \in \mathcal{O}$ and takes an action $a_t \in \mathcal{A}$ following a policy

$$\pi(a_t \mid c_t), \qquad c_t = (o_1, a_1, \dots, o_{t-1}, a_{t-1}, o_t)$$

where:
- $\mathcal{O}$, $\mathcal{A}$: the environment's observations and actions (for Wikipedia: page snippets; search, lookup, finish)
- $c_t$: the **context**, the whole history of observations and actions so far
- $\pi$: the policy, here a language model reading $c_t$ as text

Learning this policy is hard when the right next action needs reasoning over the whole history (the paper calls the mapping "highly implicit"): an act-only agent can retrieve the right pages and still fail to combine them into an answer.

ReAct's fix is one line: add language to the action space.

$$\hat{\mathcal{A}} = \mathcal{A} \cup \mathcal{L}$$

where $\mathcal{L}$ is the space of free text. An action $\hat a_t \in \mathcal{L}$ is a **thought** (or reasoning trace). It does not affect the environment, so no observation comes back. Its only effect is on the context, $c_{t+1} = (c_t, \hat a_t)$, where every later step can read it. In the paper's examples, thoughts decompose the goal into a plan ("I need to search x, find y, then find z"), inject commonsense (a pepper shaker "is more likely to appear in cabinets (1-6), countertops (1-3), ..."), extract the relevant part of an observation, track progress, handle exceptions (a failed search) and state the final answer.

Because $\mathcal{L}$ is unbounded, learning to act in it needs a strong language prior. A large pretrained model already has one, so the main experiments prompt a frozen PaLM-540B (Google's 540-billion-parameter model) and train nothing. The prompt holds a few [[In-Context Learning|in-context examples]], each a human-written trajectory where an annotator solved a task and typed their thoughts next to the actions and observations: 6 examples for HotpotQA, 3 for FEVER (more did not help on these two) and 1 to 2 for the decision tasks.

How often the model thinks depends on the task:
- **Reasoning-heavy tasks** (question answering): Thought, Action, Observation strictly alternate (dense thoughts).
- **Decision tasks with many steps** (a household game of 50+ actions): thoughts appear only where they matter, and the model decides when to think (sparse thoughts). In the game a thought is typed as a `think: ...` action and the environment replies `OK.`

The program around the model does the acting: the model writes "Thought n ... Action n", the program parses the action, calls the tool and pastes the result back as "Observation n". The paper gives no pseudocode; [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems|Lecture 10]] writes this loop out ("ReAct loop with text actions").

The authors claim four properties for ReAct: it is **intuitive and easy to design** (annotators just type their thoughts next to their actions), **general and flexible** (QA, fact checking, games, web navigation), **performant and robust** (it generalises from one to six examples and is robust to the choice of prompt), and **human aligned and controllable**. They also stress interpretability: a person can tell which information came from the model's internal knowledge and which from the environment, and can inspect the reasoning behind each action.

## Worked trace: the Apple Remote question

HotpotQA question: "Aside from the Apple Remote, what other device can control the program Apple Remote was originally designed to interact with?" The paper runs four prompting styles on it.

- **Standard** (answer directly): "iPod". Wrong.
- **CoT** (reason only): "Apple Remote was originally designed to interact with Apple TV. Apple TV can be controlled by iPhone, iPad, and iPod Touch. So the answer is iPhone, iPad, and iPod Touch." The first fact is invented and the chain follows it. Wrong.
- **Act** (act only): Search[Apple Remote], Search[Front Row], Search[Front Row (software)], then Finish[yes]. It found the right pages but could not turn them into an answer. Wrong.
- **ReAct**:

> [!example] ReAct on the Apple Remote question
> **Thought 1:** I need to search Apple Remote and find the program it was originally designed to interact with.
> **Act 1:** Search[Apple Remote]
> **Obs 1:** The Apple Remote is a remote control introduced in October 2005 by Apple ... originally designed to control the Front Row media center program ...
> **Thought 2:** Apple Remote was originally designed to control the Front Row media center program. I need to search Front Row next and find what other device can control it.
> **Act 2:** Search[Front Row]
> **Obs 2:** Could not find [Front Row]. Similar: ['Front Row Seat to Earth', 'Front Row Motorsports', 'Front Row (software)', ...]
> **Thought 3:** Front Row is not found. I need to search Front Row (software).
> **Act 3:** Search[Front Row (software)]
> **Obs 3:** Front Row is a discontinued media center software ...
> **Thought 4:** Front Row (software) is controlled by an Apple Remote or the keyboard function keys. So the answer is keyboard function keys.
> **Act 4:** Finish[keyboard function keys]

Correct. Each thought does a different job: Thought 1 plans, Thought 2 extracts a fact and sets the next subgoal, Thought 3 recovers from a failed search, Thought 4 writes the answer.

The household version (ALFWorld, "put some pepper shaker on a drawer") shows the sparse style. Act-only twice tries "take peppershaker 1 from sinkbasin 1" and gets "Nothing happens": there is no pepper shaker there. ReAct thinks once ("more likely to appear in cabinets (1-6), countertops (1-3) ..."), checks those places, finds it, thinks again only to set the next subgoal, and finishes.

## Question answering and fact checking

**HotpotQA** is multi-hop question answering: each question needs facts from two or more Wikipedia pages. **FEVER** is fact verification: label a claim SUPPORTS, REFUTES or NOT ENOUGH INFO. The model sees only the question or claim, and gets a deliberately simple Wikipedia API:
- `search[entity]`: the first 5 sentences of the entity's page, or the 5 most similar titles if there is no such page;
- `lookup[string]`: the next sentence on the current page containing the string (like Ctrl+F);
- `finish[answer]`: end the task with this answer.

It is weaker than a real retriever on purpose, to simulate how a person uses Wikipedia and to force the model to say in words what it is looking for.

The baselines are made by deleting parts of the same ReAct trajectories, so the comparison is controlled. **Standard** deletes thoughts, actions and observations. **CoT** deletes actions and observations. **CoT-SC** ([[Self-Consistency|self-consistency]]) samples 21 CoT answers at temperature 0.7 and takes the majority. **Act** deletes thoughts, which loosely resembles WebGPT (a browsing agent, though trained with imitation and reinforcement learning on a different task).

What they found:
- **ReAct beats Act on both tasks**: reasoning guides the searching and, above all, the final synthesis.
- **ReAct against CoT is split.** ReAct wins clearly on FEVER, where a claim can turn on a small detail that has to be looked up. It is slightly behind on HotpotQA.
- **Combining internal and external knowledge is best.** Two back-off rules. *ReAct → CoT-SC*: if ReAct has not answered within 7 steps (HotpotQA) or 5 (FEVER), switch to CoT-SC. *CoT-SC → ReAct*: if the majority answer gets fewer than $n/2$ of the $n$ CoT-SC votes, the model's own knowledge is unsure, so switch to ReAct. These were the best prompting methods on HotpotQA and FEVER respectively, and they match 21-sample CoT-SC with only 3 to 5 samples.

## Why ReAct and CoT fail differently

The authors hand-labelled 200 HotpotQA trajectories: 50 correct and 50 wrong, from each of ReAct and CoT.

| | ReAct | CoT |
|---|---|---|
| Of the correct answers: hallucinated reasoning or facts | 6% | 14% |
| Of the failures: hallucination | 0% | 56% |
| Of the failures: reasoning error, including loops | 47% | 16% |
| Of the failures: search returned nothing useful | 23% | n/a |
| Of the failures: label ambiguity (right answer in a different form from the label) | 29% | 28% |

1. **Hallucination is CoT's main failure** and absent from ReAct's, whose trajectories are grounded in retrieved text.
2. **The structure that grounds ReAct also makes it rigid**, so it makes more reasoning errors. A frequent one is a **loop**: the model repeats its earlier thoughts and actions. The authors suspect greedy decoding (always taking the most likely token).
3. **ReAct depends on retrieval.** A search that returns nothing useful derails the reasoning, and the model struggles to reformulate.

So the trade-off is factuality (ReAct) against flexibility (CoT), which is why the combined methods win. A side benefit of acting: some HotpotQA labels are out of date (a hotel's room count had changed), and only ReAct, reading live Wikipedia, found the up-to-date answer.

## Fine-tuning: worst to prompt small models, best to train them

Writing traces by hand does not scale, so the authors bootstrap: run ReAct (and each baseline) on training questions, keep 3,000 trajectories with correct answers, and fine-tune smaller PaLM models (8B and 62B) on them, as STaR (Zelikman et al., 2022) fine-tunes a model on its own correct rationales.

- **Prompted**, ReAct is the *worst* of the four methods on the 8B and 62B models: learning reasoning and acting from a few examples is too much for a small model.
- **Fine-tuned**, ReAct is the *best*: PaLM-8B fine-tuned on ReAct beats all four prompting methods (Standard, CoT, Act, ReAct) on PaLM-62B, and fine-tuned 62B beats all four on 540B.
- Fine-tuning on Standard or CoT trajectories does much worse than on ReAct or Act, and Standard and CoT degrade soon after fine-tuning starts while ReAct and Act keep gaining with more training steps. The authors' explanation: the former teaches the model to memorise (possibly hallucinated) facts, the latter teaches it **how to look information up**, a skill that generalises.

This points to how ReAct is used now ([[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems|Lecture 10]]): models trained on tool-use interactions ([[Toolformer]]), native [[Tool Calling|tool calling]], and supervised fine-tuning plus RL as in [[DeepSeek-R1]].

## Interactive decision making

**ALFWorld** is a text-based household game: the agent types actions ("go to cabinet 1", "clean lettuce 1 with sinkbasin 1") to reach a goal such as "examine paper under desklamp", often in 50+ steps. The baseline BUTLER is an imitation-learning agent (trained to copy expert actions) using $10^5$ expert trajectories per task type.

**WebShop** is a simulated online shop with 1.18 million real products. Given an instruction ("a nightstand with drawers, nickel finish, under $140"), the agent searches, picks a product and options, and buys. Two metrics: the score (share of required attributes the product has) and the success rate (share of episodes where it has all of them). Baselines: imitation learning on human trajectories, and imitation plus reinforcement learning.

With one or two examples in the prompt:
- **ALFWorld:** the best ReAct prompt succeeds far more often than the best Act prompt or BUTLER (71% against 45% and 37%), and even the worst ReAct prompt beats the best of both. Each task type gets six prompts (built from pairs of three annotated trajectories), and ReAct beats Act in all six controlled comparisons. Without thoughts, Act fails to break the goal into subgoals or loses track of the state.
- **WebShop:** ReAct raises the success rate by about 10 points over the previous best. Its thoughts check product options against the instruction. Act alone already matches the trained agents. All methods stay far below human experts.

**Reasoning thoughts against restated feedback.** The closest earlier system, Inner Monologue (Huang et al., 2022), feeds environment feedback to a robot's language model, but its "monologue" only restates observations and what remains to be done. The authors rewrote the ALFWorld prompts with dense thoughts that only restate the goal and current subgoal (ReAct-IM). ReAct won clearly overall and on five of six task types: ReAct-IM often misjudged when a subgoal was finished or what came next, and lacked the commonsense thoughts that say where an object is likely to be.

**Humans can edit thoughts.** In one ALFWorld failure a thought hallucinates where an object is; a human edits two thoughts and the agent succeeds. With Act or earlier RL methods that is hard: a human cannot change the model's parameters, and changing a few actions may not change the rest of the behaviour.

The same prompts on GPT-3 did better than on PaLM-540B, possibly because GPT-3 was fine-tuned to follow human instructions, so the effect is not tied to one model.

## Limits the authors report

- **Rigidity, loops and search errors**, from the failure analysis above.
- **Context length**: complex tasks with large action spaces need more demonstrations than fit in the prompt, hence fine-tuning.
- **Distance to the best systems**: prompting stays far below supervised models on HotpotQA and FEVER, and below humans on WebShop.
- **Safety**: real actions risk leaking private information or doing harm, so the experiments only allow Wikipedia and a simulated shop.

One more limit is not on the ReAct paper's list, though [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems|Lecture 10]] and the Reflexion paper both make it: ReAct does not learn across episodes, so a failed task can fail the same way next time. That motivates [[Reflexion]], whose actor is ReAct in its household-game experiments (see [[AGAI-Paper - Reflexion]]).

## How it connects to the course

- **Agent loop.** ReAct is the perceive-act loop of an [[Intelligent Agent]] in text: $c_t$ is the percept and action history, and thoughts are internal state the agent writes for itself. It is the core pattern of [[LLM Agent|LLM agents]].
- **Reasoning.** It grounds [[Chain-of-Thought Prompting]] in retrieved facts; the back-off rules use [[Self-Consistency]] ([[AGAI-L07b - Reasoning in LLMs|Lecture 7b]]).
- **Memory and planning.** The growing prompt is the agent's short-term memory ([[Agent Memory]]), and its length is a limit the authors hit. In [[AGAI-L08 - Tools, Memory and Planning|Lecture 8]]'s hotel-booking example a plan fixed in advance breaks when no hotel fits the budget; ReAct replans after every observation.
- **Tools.** Text-parsed actions became structured [[Tool Calling|tool calls]] and protocols like [[Model Context Protocol (MCP)]].

## What to be able to answer

- What goes wrong with reasoning only (CoT) and acting only (Act), with the Apple Remote example.
- The augmented action space $\hat{\mathcal{A}} = \mathcal{A} \cup \mathcal{L}$, what a thought changes and what it does not, and the kinds of useful thoughts.
- Dense against sparse thoughts and when each is used; few-shot prompting with human trajectories.
- The Wikipedia actions, the baselines and how they are built, and the two back-off rules.
- The failure analysis: hallucination for CoT, reasoning errors, loops and search errors for ReAct, and the trade-off it shows.
- The fine-tuning result and its explanation; the Inner Monologue ablation; human editing of thoughts; the reported limits.

## Exam questions

> [!exam]- (a) What weaknesses of chain-of-thought prompting and of acting-only agents does ReAct address? (b) How does ReAct change the agent's action space, and what does a thought do? (c) Why are thoughts dense on HotpotQA but sparse on ALFWorld?
> **Key points:** CoT reasons only from internal knowledge, so it hallucinates facts and propagates errors; Act-only retrieves or acts without reasoning, so it cannot combine observations into an answer or loses track; action space augmented to $\mathcal{A} \cup \mathcal{L}$; a thought does not affect the environment and gets no observation, it only extends the context $c_{t+1} = (c_t, \hat a_t)$; dense: QA needs reasoning at every step; sparse: long decision tasks need thoughts only at key points, and the model decides when.
>
> (a) Chain-of-thought reasoning happens entirely inside the model, with no contact with the outside world. The model can only use what is stored in its parameters, so it states made-up facts (on the Apple Remote question it claims the remote was designed for Apple TV) and one wrong step propagates to the answer. Acting-only agents call tools or take environment actions but do not reason, so they can find the right Wikipedia pages and still fail to combine them (Act answers "yes" to the Apple Remote question), or in a game keep issuing impossible actions because they lose track of the state.
>
> (b) ReAct adds the space of language to the actions: $\hat{\mathcal{A}} = \mathcal{A} \cup \mathcal{L}$. A language action is a thought. It does not change the environment and produces no observation; it only extends the context, $c_{t+1} = (c_t, \hat a_t)$, so later steps can use it. Thoughts decompose goals into plans, extract the relevant part of an observation, inject commonsense, track progress, handle exceptions such as a failed search, and synthesise the answer. Real actions fetch information that later thoughts reason over.
>
> (c) In question answering every step needs reasoning about what was found and what to search next, so Thought, Action and Observation alternate strictly. ALFWorld tasks take 50+ actions, most of them routine moves, so thoughts are needed only at key points (decomposing the goal, noticing a subgoal is done, guessing where an object is). The model decides itself when to think.

> [!exam]- (a) Compare how ReAct and chain-of-thought fail on HotpotQA, according to the authors' error analysis. (b) What trade-off does this show? (c) How do the authors combine the two, and why does that help?
> **Key points:** CoT: hallucination is the main failure, and CoT reaches more of its correct answers through hallucinated reasoning; ReAct: no hallucination failures, but more reasoning errors (including loops) and failures from uninformative search results; trade-off: grounded and factual against flexible; ReAct → CoT-SC when ReAct gives no answer within a step limit; CoT-SC → ReAct when the majority answer gets fewer than half the votes; uses internal and external knowledge, best prompting results.
>
> (a) In 200 hand-labelled trajectories, hallucinated facts or reasoning made up more than half of CoT's failures and none of ReAct's, and CoT also had more correct answers reached through hallucinated reasoning. ReAct failed mostly through reasoning errors, often a loop where it repeated earlier thoughts and actions, and through searches that returned nothing useful, after which it struggled to reformulate.
>
> (b) Interleaving reasoning with actions and observations makes ReAct grounded and trustworthy but less flexible in how it reasons; CoT reasons freely but has nothing to check its facts against. Neither dominates: ReAct wins on FEVER, CoT slightly on HotpotQA.
>
> (c) Two back-off rules. ReAct → CoT-SC: if ReAct has not answered within a step limit (7 on HotpotQA, 5 on FEVER), fall back to self-consistent CoT. CoT-SC → ReAct: if the majority answer among $n$ CoT samples gets fewer than $n/2$ votes, the model's own knowledge is unsure, so use ReAct to look things up. Each method covers the other's failure case, and these combinations were the best prompting methods, matching 21-sample CoT-SC with 3 to 5 samples.

> [!exam]- (a) How do the authors fine-tune smaller models with ReAct, and how do prompted and fine-tuned ReAct compare across model sizes? (b) What explanation do they give for fine-tuned ReAct beating fine-tuned chain-of-thought? (c) What does the ReAct-IM ablation on ALFWorld show?
> **Key points:** bootstrap 3,000 correct ReAct trajectories and fine-tune PaLM-8B/62B (STaR-like); prompted ReAct is worst of four methods on small models, fine-tuned it is best (8B fine-tuned beats all four prompting methods on 62B); CoT fine-tuning teaches memorising possibly hallucinated facts, ReAct teaches how to retrieve information, which generalises; ReAct-IM uses dense thoughts that only restate goal and subgoal; ReAct wins 71 to 53, ReAct-IM misjudges subgoal completion and lacks commonsense about locations.
>
> (a) Human-written traces do not scale, so they run ReAct on training questions, keep 3,000 trajectories with correct answers, and fine-tune PaLM-8B and PaLM-62B on them. Prompted, ReAct is the worst of Standard, CoT, Act and ReAct on the smaller models, since learning both reasoning and acting from a few examples is too hard for them. Fine-tuned, it is the best: PaLM-8B fine-tuned with ReAct beats all four prompting methods on PaLM-62B, and fine-tuned 62B beats all four on 540B.
>
> (b) Fine-tuning on Standard or CoT outputs teaches the model to memorise knowledge facts, which may be hallucinated. Fine-tuning on ReAct (or Act) trajectories teaches it how to access information from Wikipedia, a more general skill.
>
> (c) Inner Monologue-style thoughts only restate observations, the goal and the current subgoal. With the same trajectories rewritten in that style, ReAct beat ReAct-IM clearly overall and on five of six task types. ReAct-IM often failed to recognise when a subgoal was done or what the next one should be, and could not guess where objects would be. So the gain comes from thoughts that reason (plan, judge progress, use commonsense), beyond simply echoing feedback.

> [!exam]- Multiple choice (one answer). In ReAct, what happens when the model produces a thought? (A) The environment returns an observation describing the thought's effect. (B) The thought is appended to the context and the environment is unchanged. (C) The thought is executed as a Wikipedia search. (D) The model's weights are updated with the thought.
> **Key points:** B; thoughts are actions in the language space; no observation; only the context changes.
>
> **B.** A thought is an action in the language space $\mathcal{L}$: it does not affect the environment, so there is no observation (A is wrong; in ALFWorld the environment only replies "OK."). Searches are separate actions (C), and ReAct prompting does not update weights (D).

> [!exam]- Multiple selection (select all that apply). Which statements match the ReAct paper's results? (A) ReAct outperforms Act on HotpotQA and FEVER. (B) ReAct outperforms chain-of-thought on both HotpotQA and FEVER. (C) Hallucination is the most common failure mode of chain-of-thought on HotpotQA. (D) On ALFWorld, ReAct prompted with one or two examples outperforms an imitation-learning agent trained on far more expert trajectories. (E) Prompted ReAct is the best method on PaLM-8B.
> **Key points:** A, C, D; ReAct is slightly behind CoT on HotpotQA; prompted ReAct is worst on small models, best only after fine-tuning.
>
> **A, C and D.** B is false because ReAct is slightly behind CoT on HotpotQA (it wins on FEVER). E is false: prompted ReAct is the worst of the four methods on PaLM-8B, and only fine-tuning makes it the best.

> [!exam]- Multiple choice (one answer). Which baseline is built by removing the thoughts from ReAct trajectories? (A) Standard (B) CoT (C) CoT-SC (D) Act
> **Key points:** D; Standard removes everything; CoT removes actions and observations; CoT-SC samples CoT answers and votes.
>
> **D.** Act keeps actions and observations without thoughts. Standard removes thoughts, actions and observations; CoT removes actions and observations; CoT-SC samples 21 CoT answers and takes the majority.

## Flashcards

> [!card]- What two kinds of text does a ReAct agent generate?
> Reasoning traces (thoughts) and task-specific actions, interleaved.

> [!card]- What two failure modes of chain-of-thought does ReAct target?
> Fact hallucination and error propagation through the reasoning chain.

> [!card]- Why does chain-of-thought hallucinate facts, according to Yao et al.?
> It reasons only from internal knowledge, with no grounding in the external world.

> [!card]- What goes wrong with act-only agents on multi-hop questions?
> They retrieve relevant pages but cannot combine them into the right answer.

> [!card]- How does ReAct change the action space?
> It adds the language space: $\hat{\mathcal{A}} = \mathcal{A} \cup \mathcal{L}$.

> [!card]- What does a ReAct thought change?
> Only the context: it is appended to the history; the environment is unaffected.

> [!card]- Why does a thought produce no observation?
> It does not act on the environment, so there is no feedback.

> [!card]- Name three jobs thoughts do in ReAct.
> Decompose goals into plans, extract information from observations, handle exceptions.

> [!card]- What model and setup do ReAct's main experiments use?
> A frozen PaLM-540B prompted with a few human-written trajectories.

> [!card]- What decides whether ReAct's thoughts are dense or sparse?
> The task: reasoning-heavy QA gets dense thoughts, long decision-making tasks sparse ones.

> [!card]- Who decides when to think in ReAct's sparse mode?
> The language model itself.

> [!card]- What are the three actions of ReAct's Wikipedia API?
> search[entity], lookup[string], finish[answer].

> [!card]- Why is ReAct's Wikipedia API deliberately weak?
> To simulate human browsing and force explicit reasoning about what to retrieve.

> [!card]- What is ReAct's name for an action in the language space that does not touch the environment?
> A thought (reasoning trace).

> [!card]- How is the CoT-SC baseline built?
> Sample 21 chain-of-thought answers at temperature 0.7 and take the majority.

> [!card]- On which task does ReAct beat chain-of-thought, HotpotQA or FEVER?
> FEVER; chain-of-thought is slightly ahead on HotpotQA.

> [!card]- When does ReAct → CoT-SC back off?
> When ReAct gives no answer within a fixed number of steps.

> [!card]- When does CoT-SC → ReAct back off?
> When the majority answer gets fewer than half of the sampled votes.

> [!card]- What is ReAct's most frequent failure mode on HotpotQA?
> Reasoning errors, including loops that repeat earlier thoughts and actions.

> [!card]- What do the authors suspect causes ReAct's loops?
> Greedy decoding.

> [!card]- What trade-off does the ReAct and chain-of-thought error analysis show?
> Grounded factuality (ReAct) against reasoning flexibility (chain-of-thought).

> [!card]- How were ReAct's fine-tuning data created?
> Bootstrapping: 3,000 trajectories generated by ReAct that reached correct answers.

> [!card]- Why does fine-tuning on ReAct traces beat fine-tuning on chain-of-thought traces?
> ReAct teaches how to retrieve information; chain-of-thought teaches memorising possibly hallucinated facts.

> [!card]- How does prompted ReAct do on small models like PaLM-8B?
> Worst of the four prompting methods.

> [!card]- What is ALFWorld?
> A text-based household game with multi-step goals in simulated rooms.

> [!card]- What is WebShop?
> A simulated online shop where an agent buys products matching an instruction.

> [!card]- What is the ablation called whose thoughts only restate the goal and current subgoal?
> ReAct-IM (Inner Monologue style).

> [!card]- What did ReAct-IM's thoughts lack, compared with ReAct's?
> Judging when a subgoal is done, choosing the next one, commonsense about locations.

> [!card]- Name the four properties the authors claim for ReAct.
> Intuitive and easy to design; general and flexible; performant and robust; human aligned and controllable.

> [!card]- How can a human correct a ReAct agent mid-task?
> By editing its thoughts.

> [!card]- Why does ReAct need fine-tuning for complex tasks with large action spaces?
> They need more demonstrations than fit in the prompt.

> [!card]- True or false: in ReAct, a thought returns an observation from the environment.
> **False.** Thoughts do not touch the environment; only the context changes.

> [!card]- True or false: ReAct's main experiments fine-tune PaLM-540B on human trajectories.
> **False.** PaLM-540B is frozen and prompted with a few examples.

> [!card]- True or false: on HotpotQA, ReAct had no failures caused by hallucination in the authors' sample.
> **True.** Hallucination caused none of ReAct's failures and most of chain-of-thought's.

> [!card]- True or false: the Act baseline removes actions and observations from ReAct trajectories.
> **False.** Act removes thoughts; CoT removes actions and observations.

> [!card]- Multiple selection: which are ReAct failure modes reported on HotpotQA? (A) Loops repeating earlier steps (B) Uninformative search results (C) Hallucination as the main failure (D) Label ambiguity
> **A, B and D.** Hallucination is chain-of-thought's main failure.

> [!card]- Multiple selection: which methods does ReAct outperform on ALFWorld? (A) Act prompting (B) BUTLER imitation learning (C) ReAct-IM (D) Human experts
> **A, B and C.** Human experts were the WebShop comparison, and still far ahead there.

## Links

- **Course:** [[AGAI - Overview|Course overview]]
- **Lectures:** [[AGAI-L08 - Tools, Memory and Planning]] (planning, the ReAct loop on the Rovelli question) · [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems]] (ReAct in practice, then and now; Reflexion as the next step) · [[AGAI-L07b - Reasoning in LLMs]] (chain-of-thought, self-consistency)
- **Paper notes:** [[AGAI-Paper - Reflexion]]
- **Concepts:** [[ReAct]] · [[Chain-of-Thought Prompting]] · [[Self-Consistency]] · [[In-Context Learning]] · [[LLM Agent]] · [[Intelligent Agent]] · [[Large Language Models (LLM)]] · [[Agent Memory]] · [[Tool Calling]] · [[Toolformer]] · [[DeepSeek-R1]] · [[Model Context Protocol (MCP)]] · [[Reflexion]]
- **Source:** Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak Shafran, Karthik Narasimhan and Yuan Cao, "ReAct: Synergizing Reasoning and Acting in Language Models", ICLR 2023 (arXiv 2210.03629v3). Read: sections 1 to 6; Appendix A (GPT-3 results, outdated labels, human thought editing), B, C (HotpotQA, FEVER, WebShop and ALFWorld prompts), D (selected trajectories) and E (success and failure examples). Figures and tables used: Figure 1 (Apple Remote and pepper shaker trajectories), Table 1 and Figure 2 (HotpotQA and FEVER), Table 2 (failure modes), Figure 3 (fine-tuning), Tables 3 and 4 (ALFWorld and WebShop), Figure 5 (thought editing).
