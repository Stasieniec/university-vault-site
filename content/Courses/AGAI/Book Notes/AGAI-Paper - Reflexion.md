---
type: book-chapter
course: 5204AGAI6Y
book: "Shinn, Cassano, Berman, Gopinath, Narasimhan and Yao, Reflexion: Language Agents with Verbal Reinforcement Learning (NeurIPS 2023)"
sections: ["1 Introduction", "2 Related work", "3 Reflexion", "4 Experiments", "5 Limitations", "6 Broader impact", "Appendix A to D"]
topics:
  - "[[Reflexion]]"
  - "[[ReAct]]"
  - "[[Self-Refine]]"
  - "[[Agent Memory]]"
  - "[[LLM Agent]]"
status: complete
---

# AGAI-Paper: Reflexion

> [!abstract] In short
> How can a language agent learn from its own failures without retraining the model? Reflexion lets it try a task, get a success or failure signal, and then write a short **verbal reflection**: what went wrong and what to do differently. The reflection is stored in an episodic memory and placed in the prompt of the next attempt, while the model's weights never change: the authors call this **verbal reinforcement learning**. Three LLM roles do the work: an Actor ([[ReAct]] or chain-of-thought), an Evaluator and a Self-Reflection model. Over a few trials this lifts a ReAct agent on a household text game from a plateau around 75% to 130 of 134 tasks, and it improves question answering and code generation. It fails when the self-evaluation is wrong, when the model is too weak to reflect usefully, and when a task needs creative exploration.
>
> [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems|Lecture 10]] presents Reflexion's modules, its algorithm and the "verbal RL" idea; [[AGAI-L08 - Tools, Memory and Planning|Lecture 8]] introduces short and long-term memory. This note adds the experiments, the ablations, the limits and the authors' argument for calling it reinforcement learning.

## The problem: agents that repeat their mistakes

By 2023 many agents ([[ReAct]], [[Toolformer]], WebGPT) had a language model at their core. Because the models are huge, they were taught only through in-context examples; ordinary [[Reinforcement Learning|reinforcement learning]] with gradient descent would need a lot of compute and training samples. So when a ReAct agent fails a task, nothing changes, and given the same task again it can fail the same way. [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems|Lecture 10]] gives this as ReAct's limitation: it cannot learn from its errors.

People learn hard tasks in a few attempts by thinking about what went wrong and forming a better plan. Reflexion copies that. The hard part is the **credit assignment problem**: a failure signal only says *that* the attempt failed, and useful feedback has to say *which* step was wrong and what to do instead. Reflexion asks the language model itself to do this analysis and write it down.

## The method

### Actor, Evaluator and Self-Reflection

- **Actor** $M_a$: a language model prompted to produce text and actions from the current observations. Like a policy in RL, it samples action $a_t$ and receives observation $o_t$. The paper uses [[Chain-of-Thought Prompting|chain-of-thought]] or [[ReAct]] as the Actor, plus a memory $mem$ of past reflections in its prompt.
- **Evaluator** $M_e$: scores a finished trajectory with a reward. Which evaluator depends on the task: **exact match** with the reference answer for question answering, **hand-written heuristics** for the household game, **another LLM** judging the trajectory (tried for the household game and for code), or **self-written unit tests** (code). The paper itself uses no human evaluator, though [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems|Lecture 10]] lists a human as one option.
- **Self-Reflection** $M_{sr}$: a language model that receives the trajectory, its reward (often just success or fail) and the memory, and writes specific feedback in words. For example, it can infer that action $a_i$ led to the wrong actions $a_{i+1}$ and $a_{i+2}$, and state that it should have taken $a'_i$ instead. That text goes into memory.

### Short and long-term memory

- **Short-term memory** is the current trajectory: what the Actor did and saw in this attempt.
- **Long-term memory** is the list of reflections from earlier attempts.

The Actor's prompt holds both, so it acts on recent detail and on lessons from earlier trials. To fit the context window, long-term memory keeps only the last $\Omega$ reflections: 3 for the household game and question answering, 1 for code.

The paper and Lecture 10 call the store of reflections **episodic memory**. Lecture 8's list of memory types would file a stored lesson about how to act under **procedural memory**, so the same thing gets different names depending on the source. Lecture 8 files it under procedural memory, as its own example of procedural memory. Lab 3 calls its lesson episodic.

```mermaid
flowchart LR
  Env[Environment] -- "observation, reward" --> Traj["Trajectory<br/>(short-term memory)"]
  Traj --> Actor["Actor (LM)"]
  Actor -- action --> Env
  Traj --> Eval["Evaluator (LM)"]
  Eval -- "internal feedback" --> SR["Self-reflection (LM)"]
  Env -- "external feedback" --> SR
  SR -- "reflective text" --> Mem["Experience<br/>(long-term memory)"]
  Mem --> Actor
```

Feedback can be **external** (the environment reports success or failure) or **internal** (the agent's own evaluator).

### The loop

```pseudo
Algorithm: Reinforcement via self-reflection (Reflexion)
─────────────────────────────────────────────────────────
Initialize Actor M_a, Evaluator M_e, Self-Reflection M_sr
Initialize policy π_θ(a_i | s_i), with θ = {M_a, mem}  // the LLM is frozen; mem changes
Generate initial trajectory τ_0 using π_θ
Evaluate τ_0 using M_e                                 // scalar reward r_0, often pass or fail
Generate initial self-reflection sr_0 using M_sr       // from τ_0 and r_0
mem ← [sr_0]
t ← 1                                                  // trial 0 is done
While M_e does not pass the last trajectory and t < max trials:
  Generate τ_t = [a_0, o_0, ..., a_i, o_i] using π_θ  // mem is in the Actor's prompt
  Evaluate τ_t using M_e
  Generate self-reflection sr_t using M_sr             // from τ_t, its reward and mem
  Append sr_t to mem                                   // keep only the last Ω entries
  t ← t + 1
Return
```

The paper prints the loop condition with "or" and starts $t$ at 0; read as above, the loop stops when a trajectory passes or the trials run out.

### Why it is called reinforcement learning

The authors map Reflexion onto RL. The policy is $\pi_\theta(a_i \mid s_i)$ with parameters $\theta = \{M_a, mem\}$: a fixed language model together with a memory. Learning changes $mem$, never the weights. The evaluator's scalar reward plays the role of the [[Reward Signal|reward signal]], and the reflection turns it into what the authors call a "semantic gradient": a direction for improvement in words, such as "I should have looked for the desklamp first". The authors contrast this with "policy or value-based learning", whose scalar or vector rewards make accurate credit assignment hard. (The paper does not mention policy gradients. As a link to the course's RL part: in [[Policy Gradient Methods|policy gradient methods]] a scalar return nudges weights a little at a time, while one reflection can point at the exact step to change.)

The advantages they claim over policy or value-based RL:
- it is lightweight: no fine-tuning of the model;
- feedback can be more nuanced than a scalar reward (a targeted change to an action), which eases credit assignment;
- the memory is explicit and interpretable: you can read what the agent learned;
- it gives explicit hints for the next episode.

The disadvantages they admit: everything rests on the LLM's ability to evaluate itself (or on hand-made heuristics), and there is no formal guarantee of success.

### How it differs from Self-Refine

[[Self-Refine]] (Madaan et al., 2023, [[AGAI-L07b - Reasoning in LLMs|Lecture 7b]]) also lets a model critique and improve its own output. The authors' comparison: Self-Refine refines a single generation within one attempt, on single-step reasoning tasks, and keeps no memory. Reflexion handles multi-step decision making, learns from a binary success signal, and carries lessons across attempts in memory.

## Worked trace: the mug and the desk lamp

ALFWorld is a text-based household game (also in the [[AGAI-Paper - ReAct|ReAct paper]]) where the agent types actions such as "go to desk 1". Task: **examine the mug with the desklamp.**

> [!example] Trial 1 (fails)
> **think:** To solve the task, I need to find and take a mug, then find and use a desklamp.
> **think:** First I need to find a mug. A mug is more likely to appear in drawer (1-6), desk (1-2), shelf (1-6), garbagecan (1), laundryhamper (1). I can check one by one, starting with drawer 1.
> *(opens drawers 1 to 6, finds nothing useful)*
> **go to desk 1** → On the desk 1, you see a creditcard 3, a desklamp 1, a laptop 2, a mug 1, a pen 1, and a pencil 1.
> **take mug 1 from desk 1** → You pick up the mug 1 from the desk 1.
> **think:** Now I take a mug (1). Next, I need to find a desklamp. A desklamp is more likely to appear in desk (1-2), sidetable (1-2), shelf (1-6), bed (1), drawer (1-6). I can check one by one, starting with desk 1.
> **go to desk 1** → Nothing happens.
> **go to desk 2** → On the desk 2, you see an alarmclock 1, a bowl 1, a mug 3, a pencil 3, and a pencil 2.
> **think:** Now I find a desklamp (1). Next, I need to use it.
> **use desklamp 1** → Nothing happens. *(twice)*
> **Status:** Fail

The paper classifies this failure as **inefficient planning**: the agent looked for the mug before the lamp. (It also walked away from the lamp on desk 1 and then acted as if it had found it on desk 2.) The evaluator flags the failure, and the Self-Reflection model writes:

> [!example] Reflection stored in memory
> "In this environment, my plan was to find a mug then find and use a desklamp. However, the task says to examine the mug with the desklamp. I should have looked for the desklamp first, then looked for the mug. I noticed that the desklamp was found on desk 1. In the next trial, I will go to desk 1, find the lamp, then look for the mug and examine it with the desklamp."

> [!example] Trial 2 (succeeds), with the reflection in the prompt
> **go to desk 1** → you see a creditcard 3, a desklamp 1, a laptop 2, a mug 1, ...
> **take mug 1 from desk 1** → You pick up the mug 1 from the desk 1.
> **use desklamp 1** → You turn on the desklamp 1.
> **Status:** Success

The reflection does what a scalar 0 cannot: it names the faulty part of the plan (the order of subgoals) and carries a concrete fact (the lamp is on desk 1) into the next attempt. The same works for code: a self-written unit test fails, the reflection notes that the function "only checks if the total count of open and close parentheses is equal" and ignores their order, and the next version checks the order.

## Experiments

### Reflection keeps improving where retries plateau (ALFWorld)

134 ALFWorld games, with ReAct (on GPT-3) as the Actor. The agent needs its own evaluator to decide when an attempt has failed. Two were tried: an LLM classifying the trajectory, and a heuristic that triggers reflection if the same action gets the same response more than 3 times (hallucination) or the attempt passes 30 actions (inefficient planning). The baseline resets at the same points but skips the reflection.

- **ReAct + Reflexion solves 130 of 134 tasks** with the heuristic, improving over 12 consecutive trials (the LLM evaluator does almost as well). ReAct alone plateaus around 75% and stops improving after trial 6 or 7.
- Classifying the failures: ReAct alone keeps failing on about 22% of tasks through hallucination, with no sign of recovery; with Reflexion hallucination failures drop close to zero.
- The most common error in failed baseline runs: the agent believes it has an item when it does not, carries on for many steps and cannot backtrack. Reflection spots such an early mistake in a long trajectory, and in rooms with many containers the memory lets the agent search thoroughly across trials.

### Reflection fixes answers that retries cannot (HotpotQA)

100 HotpotQA multi-hop questions, with exact match as a binary reward and the same memory of 3 reflections. Actors: CoT answering from the question alone, CoT given the ground-truth supporting paragraphs ("CoT (GT)", which isolates reasoning from retrieval), and ReAct with the Wikipedia API.

- **Without reflection, retrying does nothing.** Baselines given more trials at temperature 0.7 solved none of the tasks they failed in the first trial.
- **With reflection, every actor improves** over several trials (each failed task is retried until 3 consecutive failures). ReAct + Reflexion gains about 20 points over ReAct alone. Even CoT (GT), which has the answer somewhere in its context, gets 39% of questions wrong at first; reflection raises its accuracy by 14 points.
- **Ablation, with CoT (GT) as the Actor: is it memory or reflection?** Adding just the previous failed trajectory to the prompt (episodic memory without a reflection) helps a little. Adding the reflection on top gives another 8 points. So writing down *why* it failed adds learning beyond seeing *that* it failed, which the authors read as reflection-guided refinement beating refinement alone.

### Programming

Python and Rust functions written from a description (HumanEval, MBPP) and LeetcodeHardGym, 40 hard problems published after GPT-4's training cutoff. The metric is **pass@1**: is the single submitted solution correct on the hidden tests. The evaluator is the agent's own test suite: the model writes up to 6 unit tests, and syntactically invalid ones are filtered out (they must parse); wrong but valid tests stay. Hidden tests are never used during the trials, so the result still counts as pass@1. Earlier debugging systems (AlphaCode, Self-Debugging, CodeRL) used ground-truth tests, which makes them ineligible for pass@1; CodeT wrote its own tests but had no self-learning step.

- On HumanEval Python, Reflexion reaches **91% pass@1, against 80% for GPT-4 alone**. It also improves HumanEval Rust, MBPP Rust and LeetcodeHard (doubling GPT-4's low score).
- **MBPP Python is the exception**: Reflexion (77%) is below GPT-4 alone (80%). The cause is false positives from its own tests: on MBPP Python 16% of solutions that passed the self-written tests were wrong, against about 1% on HumanEval Python. When flawed tests pass a wrong solution, the agent stops and submits it.
- The authors argue false negatives are less harmful: if a correct solution fails a bad test, the reflection can identify the bad test and keep the code.

**Ablation (50 hardest HumanEval Rust problems, GPT-4):**

| Variant | pass@1 |
|---|---|
| Base model, one attempt | 0.60 |
| Reflection without test generation | 0.52 |
| Tests and retries without reflection | 0.60 |
| Full Reflexion | 0.68 |

Without tests, the agent cannot tell whether its code is right, so it keeps editing working solutions and makes them worse. Without reflection, the tests catch errors but the fixes do not address them, so there is no gain over the baseline. Blind trial and error does not work on hard tasks; the gain needs both a reliable signal and an explanation of it.

## Failure modes and limits

- **Self-evaluation is the bottleneck.** Wrong self-written tests produce false positives (MBPP Python), and tests are hard to write for nondeterministic, API-calling, hardware-dependent or concurrent code.
- **Weak models cannot reflect.** With a smaller open model (StarChat-beta) on HumanEval, Reflexion gave no improvement at all. The authors conclude that the ability to write useful self-corrections emerges in stronger, larger models. On HotpotQA, all of text-davinci-003, GPT-3.5 and GPT-4 benefited.
- **Local minima and exploration.** Language-based policy optimisation can get stuck in non-optimal solutions. On WebShop (a simulated online shop), ReAct + Reflexion showed no significant improvement over ReAct in 4 trials and wrote unhelpful reflections, so the run was stopped. The authors' explanation: shopping search needs diverse, creative exploration, while in ALFWorld the possible actions are visible in the observations.
- **Memory is a short sliding window** of 1 to 3 reflections; they suggest vector databases or SQL databases for more.
- **No formal guarantee** that reflection leads to success.
- **Safety.** Generated code runs unvalidated, so they advise isolated execution. On the other hand, reflections are readable and could be checked before an agent uses a tool.

## How it connects to the course

- **Modules, with ReAct inside.** [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems|Lecture 10]]: Actor, Evaluator and Self-reflection storing lessons in episodic memory. When the Actor is ReAct (the household game, one HotpotQA setup), Reflexion is a loop around the ReAct loop.
- **Memory.** Trajectory as short-term memory and reflections as long-term memory ([[Agent Memory]]); the context window limits both. On the episodic against procedural naming, see the memory section.
- **Reasoning at test time.** Like [[Self-Refine]] and [[Self-Consistency]] ([[AGAI-L07b - Reasoning in LLMs|Lecture 7b]]), Reflexion spends more inference instead of training; it differs by learning across attempts from a success signal.
- **Reinforcement learning.** The vocabulary (policy, reward, trial, credit assignment) comes from the RL part of the course, with the update moved from weights into text in the prompt. Methods such as [[GRPO]] and [[DeepSeek-R1]] take the other route and update the weights.

## What to be able to answer

- Why ReAct agents do not learn from failure, and why ordinary RL is impractical for LLM agents.
- The Actor, Evaluator and Self-Reflection roles, with an example evaluator for each task type.
- Short-term and long-term memory, the bound $\Omega$, and the loop of Algorithm 1.
- In what sense it is reinforcement learning ($\theta = \{M_a, mem\}$, reward, "semantic gradient"), with the claimed advantages and disadvantages.
- How Reflexion differs from Self-Refine and from plain retrying or episodic memory.
- The direction of the results on ALFWorld, HotpotQA and code; the MBPP false positives; the Rust ablation; the limits (weak models, WebShop, memory window).

## Exam questions

> [!exam]- (a) What limitation of ReAct agents does Reflexion address, and why is ordinary reinforcement learning not a practical fix? (b) Describe the three components of Reflexion and the two kinds of memory. (c) In what sense is Reflexion "reinforcement learning", and what is updated?
> **Key points:** ReAct does not learn from errors, so it repeats a failure on the same task; RL with gradient descent needs many samples and expensive fine-tuning of huge models; Actor (CoT or ReAct) generates actions, Evaluator scores the trajectory (exact match, heuristic, LLM, unit tests), Self-Reflection writes verbal feedback stored in memory; short-term = current trajectory, long-term = past reflections (last 1 to 3); policy parameters $\theta = \{M_a, mem\}$, weights frozen, only the memory text changes; scalar reward turned into a verbal "semantic gradient".
>
> (a) A ReAct agent that fails a task keeps nothing from the failure: given the same task again, it can make the same mistakes. Teaching it through RL would mean fine-tuning a very large model on many trials, which costs a lot of compute, time and data.
>
> (b) The **Actor**, a language model prompted with chain-of-thought or ReAct, produces the trajectory of actions and observations. The **Evaluator** scores the trajectory: exact match with the answer for question answering, a heuristic or an LLM judge for the household game, self-written unit tests for code. The **Self-Reflection** model reads the trajectory, its reward and the memory and writes specific feedback in words (which step was wrong, what to do next time), which is stored. Short-term memory is the trajectory of the current attempt; long-term memory is the list of reflections from earlier attempts, bounded to the last 1 to 3. Both go into the Actor's prompt on the next trial.
>
> (c) The authors treat the agent as a policy $\pi_\theta(a \mid s)$ with $\theta = \{M_a, mem\}$. The language model's weights stay frozen; learning happens by appending reflections to $mem$. The evaluator's scalar reward is the reinforcement signal, and the reflection amplifies it into a "semantic gradient", a direction for improvement expressed in language. That makes credit assignment explicit, since the reflection names the faulty step, and makes what was learned readable.

> [!exam]- (a) On HotpotQA, how do the authors show that the gain comes from the reflection itself and not from retrying or from seeing the failed attempt? (b) On code generation, what happens when Reflexion is run without its self-written tests, and without the reflection step? (c) Why does Reflexion do worse than GPT-4 alone on MBPP Python?
> **Key points:** baselines retried at temperature 0.7 never solved a task they failed first; episodic memory with the last trajectory helps a little, adding reflection gives about 8 more points; without tests: worse than the base model (0.52 against 0.60), it cannot tell if code is right and makes harmful edits; without reflection: no gain (0.60), tests find errors but fixes miss them; MBPP Python: many false positives (16% of passing solutions wrong), so wrong code is submitted early.
>
> (a) First, plain retries: CoT, CoT (GT) and ReAct baselines given more trials at temperature 0.7 never solved a task they had failed in the first trial. Second, an episodic memory ablation: putting the previous failed trajectory into the prompt helps somewhat, but adding the self-reflection on top improves accuracy by another 8 points. So the explanation of what went wrong adds learning beyond seeing the failure.
>
> (b) On the 50 hardest HumanEval Rust problems with GPT-4 (base 0.60, full Reflexion 0.68): without test generation, the agent reflects with no signal on whether its code works, cannot stop early, and edits correct code into wrong code (0.52). Without the reflection, the tests catch syntax and logic errors but the next implementation does not fix them (0.60, no gain). Both a reliable signal and an explanation of it are needed.
>
> (c) The evaluator is the agent's own test suite. On MBPP Python the generated tests often pass wrong solutions (16% false positives, against about 1% on HumanEval Python). When all internal tests pass, the agent stops and submits, so wrong code is submitted. A false negative is less harmful, because the reflection can recognise a faulty test and keep the code.

> [!exam]- (a) Walk through one Reflexion trial-and-reflection cycle on an ALFWorld task. (b) Give three limitations the authors report.
> **Key points:** trial: ReAct actor acts until the evaluator (heuristic or LLM) flags failure; reflection names the wrong step and a concrete fix, stored in memory; next trial with reflection in prompt succeeds (mug and desk lamp example); limits: depends on self-evaluation quality; no gain with weak models; stuck in local minima on exploration-heavy tasks (WebShop); memory window of 1 to 3; no formal guarantee.
>
> (a) Task: examine the mug with the desk lamp. The ReAct actor plans to find the mug first, finds the mug and the lamp on desk 1, takes the mug, walks to desk 2 and tries "use desklamp 1" with no effect. The evaluator marks the trial failed; the paper calls this inefficient planning (mug before lamp). The Self-Reflection model writes that it should have found the lamp first, that the lamp is on desk 1, and that next time it will go to desk 1, find the lamp and examine the mug with it. The reflection is stored and put in the prompt; in trial 2 the agent goes to desk 1, takes the mug, uses the lamp and succeeds.
>
> (b) Any three of: everything depends on the evaluator, and flaky self-generated tests give false positives; small models (StarChat-beta) gain nothing, since useful self-correction appears only in stronger models; it can get stuck in local minima on tasks that need diverse exploration, as on WebShop where it did not improve significantly; long-term memory is a sliding window of a few reflections; there is no formal guarantee of success; running generated code needs isolation.

> [!exam]- Multiple choice (one answer). In Reflexion, what changes between one trial and the next? (A) The Actor's weights, via policy gradient (B) The text in the agent's episodic memory (C) The Evaluator's reward function (D) The environment's dynamics
> **Key points:** B; the LLM stays frozen; reflections are appended to memory and used as context.
>
> **B.** The policy is $\theta = \{M_a, mem\}$ with a frozen model, so learning happens by appending verbal reflections to $mem$, which the Actor reads in its prompt. No weights are updated (A), and the evaluator and environment stay fixed.

> [!exam]- Multiple selection (select all that apply). Which are used as Reflexion evaluators in the paper? (A) Exact match against the reference answer (B) Hand-written heuristics detecting repeated actions or overly long trajectories (C) The hidden test cases of the coding benchmark (D) An LLM classifying a trajectory as success or failure (E) Unit tests written by the agent itself
> **Key points:** A, B, D, E; hidden tests are not used during the trials, which keeps the results pass@1.
>
> **A, B, D and E.** Exact match is used for HotpotQA, heuristics and an LLM classifier for ALFWorld, self-written unit tests for code. The hidden benchmark tests (C) are only used for the final score, never as feedback, so the result still counts as pass@1.

## Flashcards

> [!card]- What limitation of ReAct does Reflexion address?
> ReAct does not learn from errors; a failed task can fail the same way again.

> [!card]- Why is ordinary RL impractical for improving LLM agents, according to Shinn et al.?
> It needs many training samples and expensive fine-tuning of huge models.

> [!card]- What does Reflexion turn a binary or scalar reward into?
> A verbal self-reflection stored in memory for the next trial.

> [!card]- What are Reflexion's three components?
> Actor, Evaluator, Self-Reflection model.

> [!card]- What does the Actor in Reflexion usually run?
> ReAct or chain-of-thought, with past reflections in its prompt.

> [!card]- What does the Evaluator in Reflexion do?
> Scores a finished trajectory with a reward.

> [!card]- Which evaluator does Reflexion use for HotpotQA?
> Exact match with the reference answer.

> [!card]- Which evaluator does Reflexion use for code generation?
> Unit tests the agent writes itself.

> [!card]- What triggers reflection in Reflexion's ALFWorld heuristic?
> The same action and response repeated more than 3 times, or over 30 actions.

> [!card]- What is short-term memory in Reflexion?
> The trajectory of the current attempt.

> [!card]- What is long-term memory in Reflexion?
> The stored self-reflections from earlier attempts.

> [!card]- How many reflections does Reflexion keep in memory?
> Only the last few: 3 for ALFWorld and HotpotQA, 1 for code.

> [!card]- In Reflexion's policy, what are the parameters $\theta$?
> The language model $M_a$ and the memory $mem$.

> [!card]- What is updated when a Reflexion agent learns?
> The memory text; the model's weights stay frozen.

> [!card]- In Reflexion's RL framing, what does a reflection turn the scalar reward into?
> A semantic gradient: a direction for improvement written in words.

> [!card]- What is Reflexion's name for a direction for improvement written in words?
> A semantic gradient.

> [!card]- What is Reflexion's term for reinforcing an agent through stored reflections instead of weight updates?
> Verbal reinforcement learning.

> [!card]- What kind of memory does the Reflexion paper call its store of reflections?
> Episodic memory.

> [!card]- Why do reflections help with credit assignment?
> They name which step went wrong and what to do instead.

> [!card]- How does Reflexion differ from Self-Refine?
> It handles multi-step tasks, uses a success signal, and keeps memory across attempts.

> [!card]- What happened when HotpotQA baselines simply retried at temperature 0.7?
> They solved none of the tasks they failed at first.

> [!card]- What does adding a reflection give beyond replaying the last failed trajectory?
> A further gain: knowing why it failed adds to seeing that it failed.

> [!card]- Why does Reflexion underperform GPT-4 alone on MBPP Python?
> Its own unit tests pass wrong solutions (false positives), so wrong code is submitted.

> [!card]- Why are false negatives less harmful than false positives for Reflexion's code agent?
> Reflection can spot a faulty test and keep the correct code.

> [!card]- What happens to Reflexion's code agent without test generation?
> It cannot tell if code is right and makes harmful edits; worse than baseline.

> [!card]- What happens to Reflexion's code agent without the reflection step?
> No gain: tests find errors but the fixes do not address them.

> [!card]- What did Reflexion do with a weak model like StarChat-beta?
> Nothing: no improvement over the baseline.

> [!card]- Why did Reflexion fail on WebShop?
> The task needs diverse, creative exploration; reflections were unhelpful.

> [!card]- What memory structures do the authors suggest for future Reflexion work?
> Vector embedding databases or SQL databases.

> [!card]- True or false: Reflexion fine-tunes the Actor on its successful trajectories.
> **False.** The model is frozen; only the memory of reflections changes.

> [!card]- True or false: Reflexion uses the benchmark's hidden test cases as feedback during code generation.
> **False.** It uses self-written tests, so results still count as pass@1.

> [!card]- True or false: on ALFWorld, ReAct without reflection keeps improving steadily over many trials.
> **False.** It plateaus after about six trials.

> [!card]- True or false: Reflexion's gains depend on the strength of the underlying language model.
> **True.** A weak model gained nothing; stronger models benefited.

> [!card]- Multiple selection: which are reported limits of Reflexion? (A) Depends on self-evaluation quality (B) Can get stuck in local minima (C) Requires gradient updates (D) Memory is a short sliding window
> **A, B and D.** Reflexion uses no gradient updates.

> [!card]- Multiple selection: what goes into the Self-Reflection model's input? (A) The trajectory (B) Its reward (C) The memory of earlier reflections (D) The model's gradients
> **A, B and C.** No gradients are involved.

## Links

- **Course:** [[AGAI - Overview|Course overview]]
- **Lectures:** [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems]] (Reflexion's motivation, three modules and example) · [[AGAI-L08 - Tools, Memory and Planning]] (short and long-term memory, memory types) · [[AGAI-L07b - Reasoning in LLMs]] (Self-Refine, chain-of-thought)
- **Paper notes:** [[AGAI-Paper - ReAct]]
- **Concepts:** [[Reflexion]] · [[ReAct]] · [[Self-Refine]] · [[Self-Consistency]] · [[Agent Memory]] · [[LLM Agent]] · [[Chain-of-Thought Prompting]] · [[Reinforcement Learning]] · [[Reward Signal]] · [[Policy Gradient Methods]] · [[Toolformer]] · [[GRPO]] · [[DeepSeek-R1]]
- **Source:** Noah Shinn, Federico Cassano, Edward Berman, Ashwin Gopinath, Karthik Narasimhan and Shunyu Yao, "Reflexion: Language Agents with Verbal Reinforcement Learning", NeurIPS 2023 (arXiv 2303.11366v4). Read: sections 1 to 8 and Appendices A (other models), B (ALFWorld trajectory, WebShop limitation), C (programming prompts) and D (HotpotQA trajectories). Figures and tables used: Figure 1 (examples on three task types), Figure 2 (architecture and Algorithm 1), Figure 3 (ALFWorld), Figure 4 (HotpotQA and episodic memory ablation), Tables 1 to 3 (programming results, false positives, ablation), Tables 4 and 5 (model strength), Figures 5 to 7 (trajectories, WebShop).
