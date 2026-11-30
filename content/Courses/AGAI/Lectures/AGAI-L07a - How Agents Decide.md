---
type: lecture
course: 5204AGAI6Y
week: 4
lecture: 7
date: 2026-11-17
book_sections: ["Russell and Norvig, AIMA, Ch 7", "Russell and Norvig, AIMA, Ch 13"]
topics:
  - "[[Knowledge-Based Agent]]"
  - "[[Rational Agent]]"
  - "[[Intelligent Agent]]"
  - "[[Belief State]]"
  - "[[Partial Observability]]"
  - "[[BDI Model]]"
  - "[[CAES Model]]"
  - "[[LLM Agent]]"
  - "[[Multi-Agent System]]"
status: complete
---

# AGAI-L07a: How Agents Decide

> [!abstract] In short
> A guest lecture by Annet Onnes on how an agent decides what to do. A symbolic (knowledge-based) agent decides by logical inference over a knowledge base, which works only as far as that knowledge base represents the world, and the frame problem, the qualification problem and grounding show why it never fully does. Under uncertainty the agent switches to probability and utility, and picks the action with the highest expected utility given its belief state. A subsymbolic agent learns its knowledge from data and maps percepts straight to actions; Onnes asks whether LLMs combine the two kinds, and whether agentic AI is AI agents in a multi-agent setting, and leaves both open.
>
> Examined on the final exam (material from Lecture 6b onwards).

## The question: what do decisions tell us about multi-agent dynamics?

The key question of multi-agent systems is **what dynamics can emerge between agents**. Onnes's angle is one level down: how agents decide. Knowing how each agent makes its decisions helps us form hypotheses about what happens when many of them interact, and about how this relates to agentic AI.

She picks up where Giovanni Sileno left off in [[AGAI-L06b - What Would Make a Chatbot an Agent|Lecture 6b]]: a symbolic AI agent has a **body**, which provides percepts to the mind and realises actions in the environment, and a **mind**, which controls the body using memory and some form of purpose. Her picture of such a mind is the [[BDI Model|BDI]] loop: percepts come in, a reasoning step draws on goals, beliefs, intentions and a **plan library** (the agent's stock of ready-made plans), and actions go out; Sileno's [[CAES Model]] is the updated framework.

She also reopens his distinction under the question **"Agentic AI or AI agent: two opposite approaches or not?"** On one side is the **autonomous agent**, where the workflow is governed by the agents, pictured as a single **AI agent** with its tools. On the other is the **agentic workflow**, where the workflow governs the agents, pictured as **agentic AI**: several agents around an orchestrator. She does not answer the question directly. She comes back to the single AI agent after the symbolic part, to ask what goes inside it, and closes by framing agentic AI as AI agents in a multi-agent setting.

## Rational decisions as logic

What does it mean to decide *rationally*? Aristotle thought of thinking rationally as following **irrefutable reasoning processes**. On this view, **rational decisions are conclusions about what to do that follow from given premises**. This was the founding of the field of **logic**: a way of representing what is known in order to irrefutably arrive at conclusions from given premises.

Russell and Norvig's definition of a rational agent (see [[Rational Agent]]) adds a clause:

> [!definition] Rational agent (Russell and Norvig)
> "A **rational agent** is one that acts so as to achieve the best outcome, or when there is uncertainty, the best expected outcome."

Logic handles the first half of that definition; probability and utility handle the "when there is uncertainty" clause.

## Knowledge-based agents

A **symbolic** or **knowledge-based agent** (see [[Knowledge-Based Agent]]) uses logic to be rational. Its central design choice is to **separate the knowledge base from the inference engine**:

- The **knowledge base (KB)** consists of **sentences**, also called **axioms**: statements in a formal language about the world. This is **domain-specific content**: facts about this particular environment and task.
- The **inference engine** holds **domain-independent algorithms** that work out what follows from the sentences. The agent **queries** what is known to figure out what to do.

```mermaid
flowchart LR
  ENV((environment)) -->|percepts| S[sensors]
  S --> IE["inference engine<br/>(domain-independent algorithms)"]
  IE <--> KB["knowledge base<br/>(domain-specific content)"]
  IE --> E[effectors]
  E -->|actions| ENV
```

The appeal is that the designer "only" needs to specify **what the agent knows and what its goals are**; the same inference engine then works for any domain. The scare quotes are Onnes's: writing down what the agent knows turns out to be the hard part.

Done well, a knowledge-based agent can:

1. **deduce**, to the extent possible, **the state of the world** given its **percept history**;
2. **keep track** of the world efficiently, without going back into the whole perception history for each inference;
3. use **logical inference** to construct **plans** that are **guaranteed** to achieve its **goals**.

Onnes herself is doubtful about the third promise. A guarantee derived by logic is only as good as the knowledge base it was derived from, and the sections below show why that knowledge base is never quite right.

## Logic: syntax, semantics and entailment

Three ingredients turn sentences into reasoning:

- **Syntax**: the rules of the language for writing sentences, so knowledge can be represented in them.
- **Semantics**: gives sentences meaning **with respect to possible worlds**. A possible world (logic also calls it a **model**) is one complete way things could be; the semantics says, for each world, whether a sentence is true in it.
- **Entailment**: the idea that one sentence **follows logically** from another.

> [!definition] Entailment
> A knowledge base KB **entails** a sentence $\alpha$, written $KB \models \alpha$, if and only if $\alpha$ is true in **all worlds where KB is true**.

**Logical inference** is applying the definition of entailment to derive conclusions. There are many different algorithms that do this, the **inference engines**.

> [!example] Example from outside the lecture: entailment by listing worlds
> Let KB contain two sentences: "if it rains, the grass is wet" ($Rain \Rightarrow Wet$) and "it rains" ($Rain$). With two propositions there are four possible worlds:
>
> | $Rain$ | $Wet$ | KB true? | $Wet$ true? |
> |---|---|---|---|
> | false | false | no | no |
> | false | true | no | yes |
> | true | false | no (the rule fails) | no |
> | true | true | **yes** | **yes** |
>
> KB is true in one world only, and $Wet$ is true there, so KB entails $Wet$. A KB with only $Rain \Rightarrow Wet$ does not entail $Wet$: it is also true in the first world, where the grass is dry.

## Inference engines

Onnes names two families of inference engine.

**Model checking** enumerates all possible models (worlds) to check that a sentence is true in every model in which KB is true. This is the table above, done by brute force: a direct application of the definition. Its weakness is size (from outside the lecture: with $n$ propositions there are $2^n$ worlds).

**Theorem proving** searches for a **proof**: a chain of inference steps from the sentences in the KB to the query. Russell and Norvig's argument for it:

> "Finding a proof can be more **efficient** because the proof can ignore irrelevant propositions, no matter how many of them there are."

Example from outside the lecture: add a thousand unrelated facts about the weather in Rome to the rain KB, and model checking has to go through $2^{1002}$ worlds, while the proof that the grass is wet still takes one step (from $Rain$ and $Rain \Rightarrow Wet$, conclude $Wet$).

## Planning by inference

How does inference lead to a **decision**? The agent turns planning into an inference problem:

1. **Construct a sentence** that includes the **initial state**, the **possible actions** and the **goal**.
2. **Present the sentence and the KB to an inference engine** (a **solver**).
3. **Distil the plan from the resulting model.**

(From outside the lecture: the model the solver returns is a world in which the KB and the sentence both hold. An action is written as a proposition with a time step, such as $Move_1$ for "move at step 1", so a world says which actions happen at which step. The actions true in that world, in time order, are the plan.)

Onnes adds "sounds familiar?" (our reading, not hers: possibly a nod to prompting an [[LLM Agent]] with a situation, tools and a task and reading the plan off its output). Her conclusion: **a carefully constructed knowledge base is needed for inference like this to work.**

## Representing the world

> [!definition] The knowledge representation challenge (Onnes)
> Representing **all relevant** aspects of the agent's environment needed for an agent to decide, but **no more**.

Too little and the agent cannot derive what it needs; too much and inference drowns in irrelevant detail. Representing the environment, and how it can change, in axioms requires **generalising**: axioms describe in general terms how actions change the world. Two things resist being written that way: everything an action leaves alone, and every exception to a rule.

**The frame problem: what remains unchanged is not represented.** Example from outside the lecture: an axiom says "moving to the kitchen makes the robot be in the kitchen". It says nothing about what the move leaves alone: the lights are still on, the door is still closed, the cup is still on the table. Unless the KB also states that moving does not change the lights (and the door, and the cup...), the agent can no longer conclude that the lights are on after it moves. Writing that down for every action and every fact is impractical.

**The qualification problem: specifying all exceptions is not feasible.** Example from outside the lecture: "turning the key starts the car" fails with a flat battery, an empty tank, a blocked exhaust, a broken starter motor, and so on without end. Every rule about actions needs qualifications, and listing them all is impossible, so the problem **persists** however careful the designer is.

So designers have to use **good judgement** in deciding how detailed they want to be in specifying their model. A guarantee from logic holds inside the model; whether the model fits the world is the designer's call.

Because the agent perceives only part of the world, it rarely knows the exact current state. What it keeps instead is a **belief state**:

> [!definition] Belief state (Onnes's wording)
> A representation of the **set of all possible current states** of the world.

For a logical agent this is literally a set: every state consistent with what it has perceived so far. (From outside the lecture: under uncertainty it becomes a probability distribution over those states, the [[Belief State]] used for POMDPs (partially observable Markov decision processes) in the RL course.)

### Grounding

A deeper question: **how do we know that what is in the agent's KB is true in the real world?** What is the connection between what is in the "mind" and what is out there? Onnes leaves two candidate answers as questions: **the agent's sensors** (percepts tie sentences to the world), or **learning rules** (the agent revises its knowledge from experience). This is the **grounding** problem, and it comes back with subsymbolic agents.

## Deciding under uncertainty

Logic assumes the agent knows enough to derive guaranteed conclusions. Real agents need to handle **uncertainty**, for two reasons:

- **[[Partial Observability|Partial observability]]**: the agent is unable to represent the environment fully, because it cannot observe all of it.
- **Nondeterminism**: an action will not always have the planned effect.

So a plan "guaranteed to achieve the goal" usually does not exist: the agent does not know exactly where it starts, and its actions may not do what it planned. Russell and Norvig (chapter 13):

> "The right thing to do, the **rational decision**, therefore depends on both the relative importance of various **goals** and the **likelihood** that, and degree to which, they will be achieved."

Two theories supply the two halves of that sentence:

- **Probability theory** represents and reasons about **degrees of belief** in relevant sentences: how likely the agent thinks something is (the likelihood half).
- **Utility theory** represents and reasons about **preferences** between the different possible **outcomes** of the various plans (the importance half).

> [!definition] Decision theory and the maximum expected utility principle
> **Decision theory = probability theory + utility theory.**
>
> **Maximum expected utility (MEU) principle:** "An agent is rational if and only if it chooses the action that yields the highest expected utility, averaged over all the possible outcomes of the action."

So an agent **decides depending on the probabilistic predictions about action outcomes, given the belief state.** In symbols (standard form, from outside the lecture; [[AGAI-Book Ch2 - Intelligent Agents]] gives it for a known state, here adapted to a belief state):

$$EU(a \mid b) = \sum_{s'} P(s' \mid a, b)\, U(s'), \qquad a^* = \arg\max_a EU(a \mid b)$$

where:
- $b$: the agent's belief state (what it currently thinks the world might be like)
- $a$: an action it could take; $s'$: a possible outcome of that action
- $P(s' \mid a, b)$: the probability of outcome $s'$ if it takes $a$, given its beliefs
- $U(s')$: the utility of the outcome, a number expressing how much the agent prefers it
- $a^*$: the rational choice, the action with the highest expected utility

> [!example] Example from outside the lecture: taking an umbrella
> The agent believes rain has probability 0.3. Utilities: umbrella, rain 7; umbrella, no rain 8 (carrying it is a nuisance); no umbrella, rain 0; no umbrella, no rain 10.
>
> - $EU(\text{take}) = 0.3 \cdot 7 + 0.7 \cdot 8 = 7.7$
> - $EU(\text{leave}) = 0.3 \cdot 0 + 0.7 \cdot 10 = 7.0$
>
> It takes the umbrella. With rain at 0.1 the numbers become 7.9 and 9.0, and it leaves it. Same preferences, different beliefs, different decision. It never knows which outcome it will get, and it does not need to.

### Probabilistic inference

Where do the probabilistic predictions of action outcomes come from? The symbolic picture stays, with one change: **the knowledge base is a probability distribution** (over the possible worlds), and the inference engine uses **Bayes' rule and other rules of probability to compute queries**. Onnes again says "this may start to sound familiar...". Bayes' rule (stated here; the lecture only names it):

$$P(A \mid B) = \frac{P(B \mid A)\, P(A)}{P(B)}$$

It turns what the agent knows about how evidence arises ($P(B \mid A)$) into what the evidence says about the world ($P(A \mid B)$), which is how a new percept updates the belief state.

## Taking stock: how symbolic agents decide

- In essence, symbolic AI agents **decide what to do through reasoning**. They are **rational** agents by reasoning logically, and **reasoning in symbolic AI is inference in a knowledge base**.
- The challenges of making rational decisions this way:
  - **representing the environment sufficiently well to reason about it** (frame, qualification, grounding);
  - **finding efficient inference algorithms that result in workable plans** (model checking against theorem proving).

## Subsymbolic agents

Onnes returns here to the single AI agent from the autonomous-agent side of her pairing and asks: **are rational agents always symbolic AI agents?** Her answer, by example, is no. An AI agent is still the perceive-act box of [[Intelligent Agent|Russell and Norvig]]: percepts come in through sensors, actions go out through actuators, and something in between decides. That something can be **symbolic** or **subsymbolic**.

> [!definition] Subsymbolic AI agents (Onnes)
> - **Represent knowledge implicitly** by **learning from experience or data**: information is encoded in numerical parameters or distributed patterns, which are adjusted to improve performance.
> - **Map inputs to actions**: they often use learned functions, such as neural networks, to turn percepts into actions.
> - The agent **decides** based on the **output of its function** given some input (percepts about the state of the world).

There is no knowledge base to query and no explicit inference: the decision is whatever the learned function outputs. (Example not from her lecture: the deep RL policy networks of Lecture 4.)

### Representing the world through data: better grounding?

For a subsymbolic agent, the "knowledge" is **learned**, and the connection between what is in the "mind" and what is out there is **based on percepts**: the parameters were fitted to data the agent perceived, rather than written down by a designer. That looks like an answer to the grounding question. Onnes's caveat: **perceiving the world through data is not trivial**. She does not expand (from outside the lecture: data can be noisy, biased or unrepresentative of the situations the agent will meet).

## Hybrid agents

AI research went through phases, swinging between symbolic and subsymbolic approaches. Each is strong where the other is weak:

| | Symbolic | Subsymbolic |
|---|---|---|
| Knowledge | explicit sentences in a KB | implicit, in learned parameters |
| Decides by | inference in the KB | output of a learned function |
| Strengths | strong **reasoning**, **interpretable** | **generalises well**, **less knowledge engineering** |
| Weakness | **fragile in new settings** | **hard to interpret** |
| Grounding | open question (sensors? learning rules?) | based on percepts, but perceiving through data is not trivial |

Onnes does not say why symbolic agents are fragile in new settings. An explanation from outside the lecture: their axioms cover only what the designer anticipated, and a situation outside them leaves the inference engine with nothing to work from.

The obvious move is a **hybrid agent** that combines the two. Onnes's question: **are LLMs the step we needed to combine symbolic and subsymbolic approaches?** She leaves it open. The cases for and against (neither from the lecture): for, an LLM is subsymbolic inside (billions of learned parameters) but works with symbols on the outside (language, code, chain-of-thought reasoning written as text). Against, its reasoning carries none of the guarantees of an inference engine, and it is no easier to interpret than any other neural network.

## Agentic AI: AI agents in a multi-agent setting?

Onnes ends by asking whether **agentic AI could be AI agents in a multi-agent setting**: several AI agents around an orchestrator, each one an agent in Russell and Norvig's sense. She sets it up as an exercise, filling in the parts of the agent box for one agent in such a system, and leaves the answers blank. One way to fill them in (not from the lecture), for an LLM-based agent inside an agentic system:

- **Sensors:** the text that reaches the agent: user messages, tool results, messages from the orchestrator and other agents.
- **Agent program:** the LLM plus its harness (prompt, memory, planning, guardrails).
- **Actuators:** what it can do to the world: tool calls, generated text, messages to other agents.
- **Environment:** the user, the tools and files, and **the other agents**, whose behaviour it cannot fully observe or predict, which makes the environment partially observable and nondeterministic from its point of view.

The last line is the point of the framing. If agentic AI is a [[Multi-Agent System|multi-agent system]], then the key question from the start of the lecture applies: what dynamics emerge between the agents, and how each one decides (symbolically, subsymbolically, or as a hybrid) is what lets us hypothesise about them. A reading of her opening question that fits this framing (not from the lecture): the single AI agent is the building block and agentic AI is several of them with an orchestrator, so the two are not opposites, because one is built from the other.

## What to be able to answer

- What a knowledge-based agent is: KB against inference engine, what each holds, and the three things it enables.
- Syntax, semantics and entailment; the definition of entailment; checking it by listing worlds.
- Model checking against theorem proving, and why proofs can be more efficient.
- The three steps of planning by inference, and what they need.
- The frame problem and the qualification problem with an example each; the belief state; the grounding question.
- The two sources of uncertainty; decision theory; the MEU principle, with a computed example.
- Subsymbolic agents, and symbolic against subsymbolic strengths and weaknesses; whether LLMs are hybrids.
- Agentic AI as AI agents in a multi-agent setting: sensors, program, actuators, environment.

Full model answers are in the exam questions below.

## Exam questions

> [!exam]- (a) Describe the architecture of a knowledge-based agent and say what is domain-specific and what is domain-independent. (b) Define entailment. (c) Compare model checking and theorem proving as inference engines.
> **Key points:** KB of sentences (axioms), domain-specific, separated from a domain-independent inference engine; designer "only" specifies knowledge and goals; KB entails α iff α is true in all worlds where KB is true; model checking enumerates all models; theorem proving builds a proof that can ignore irrelevant propositions, so it can be more efficient.
>
> (a) A knowledge-based (symbolic) agent separates a knowledge base from an inference engine. The knowledge base consists of sentences, or axioms, in a formal language: domain-specific content about this environment and task. The inference engine is a set of domain-independent algorithms that derive what follows from the sentences; the agent queries what it knows to figure out what to do. The designer then "only" has to specify what the agent knows and what its goals are. Such an agent can deduce the state of the world from its percept history, keep track of the world without revisiting that history for every inference, and use logical inference to construct plans guaranteed to achieve its goals.
>
> (b) Semantics gives sentences meaning relative to possible worlds (models). A knowledge base KB entails a sentence α if and only if α is true in all worlds where KB is true. Logical inference is applying this definition to derive conclusions.
>
> (c) Model checking enumerates all possible models and checks that the sentence is true in every model in which KB is true: a direct use of the definition, but the number of models grows with every proposition (from outside the lecture: $2^n$ for $n$ propositions). Theorem proving searches for a chain of inference steps from the KB to the sentence. Finding a proof can be more efficient because the proof can ignore irrelevant propositions, no matter how many there are.

> [!exam]- A knowledge-based agent is promised plans "guaranteed to achieve its goals". (a) Describe planning by inference. (b) Explain the frame problem and the qualification problem, with an example of each. (c) Why do these problems, and the grounding question, weaken the guarantee?
> **Key points:** sentence with initial state, actions and goal, given with the KB to a solver, plan distilled from the resulting model; frame problem: what stays unchanged is not represented; qualification problem: listing all exceptions is infeasible; representing the world requires generalising, which runs into both, so designers must judge the level of detail; grounding asks whether the KB is true in the world, an open question.
>
> (a) The agent constructs a sentence describing the initial state, the possible actions and the goal, presents it together with the KB to an inference engine (a solver), and distils the plan from the resulting model (from outside the lecture: the actions true at each time step in the world the solver found). This only works with a carefully constructed knowledge base.
>
> (b) The frame problem: axioms describe what actions change, but what remains unchanged is not represented. After "move to the kitchen", the agent cannot conclude that the lights are still on unless the KB says that moving does not affect the lights, and such statements would be needed for every action and every fact. The qualification problem: rules about actions have exceptions, and specifying all of them is not feasible. "Turning the key starts the car" fails with a flat battery, an empty tank, a blocked exhaust and endless other cases.
>
> (c) The guarantee holds inside the model. Representing the environment and how it changes in axioms requires generalising, and generalisation runs into both problems: what actions leave unchanged and the exceptions to rules cannot all be written down. So designers must judge how detailed to be, aiming to represent all relevant aspects but no more, and the model never fits the world exactly. Grounding goes further: how do we know that what is in the KB is true in the real world at all? Onnes leaves it as an open question, pointing at the agent's sensors or learning rules as possible links. A plan guaranteed by the KB can therefore still fail in the world.

> [!exam]- (a) Name the two sources of uncertainty an agent must handle, and say why they make purely logical planning insufficient. (b) State decision theory and the maximum expected utility principle. (c) An agent believes it will rain with probability 0.4. Utilities: umbrella, rain 6; umbrella, no rain 8; no umbrella, rain 0; no umbrella, no rain 10. What does a rational agent do?
> **Key points:** partial observability (cannot represent the environment fully) and nondeterminism (actions do not always have the planned effect) rule out guaranteed plans; the rational decision weighs importance of goals against likelihood of achieving them; decision theory = probability theory (degrees of belief) + utility theory (preferences over outcomes); MEU: rational iff it chooses the action with the highest expected utility; EU(take) = 7.2 > EU(leave) = 6.0, take the umbrella.
>
> (a) Partial observability: the agent is unable to represent the environment fully. Nondeterminism: an action will not always have the planned effect. Together they mean a plan guaranteed to achieve a goal usually does not exist, so the rational decision depends on both the relative importance of the goals and the likelihood that, and the degree to which, they will be achieved.
>
> (b) Probability theory represents and reasons about degrees of belief in sentences; utility theory represents and reasons about preferences between the possible outcomes of plans. Decision theory is their combination. The maximum expected utility principle: an agent is rational if and only if it chooses the action that yields the highest expected utility, averaged over all possible outcomes of the action. The agent thus decides from probabilistic predictions of action outcomes given its belief state.
>
> (c) Onnes states the MEU principle in words only, so this computation is practice beyond her material. $EU(\text{take}) = 0.4 \cdot 6 + 0.6 \cdot 8 = 2.4 + 4.8 = 7.2$. $EU(\text{leave}) = 0.4 \cdot 0 + 0.6 \cdot 10 = 6.0$. The rational agent takes the umbrella.

> [!exam]- (a) How does a subsymbolic agent represent knowledge and decide? (b) Compare symbolic and subsymbolic agents. (c) Discuss whether LLMs could be the step that combines the two.
> **Key points:** knowledge implicit, learned from data, in numerical parameters adjusted to improve performance; decides by the output of a learned function (neural network) on percepts; symbolic: strong reasoning, interpretable, fragile in new settings; subsymbolic: generalises, less knowledge engineering, hard to interpret; whether LLMs combine the two is left open, and an answer argues one side.
>
> (a) A subsymbolic agent represents knowledge implicitly by learning from experience or data: information is encoded in numerical parameters or distributed patterns, adjusted to improve performance. It maps inputs to actions with a learned function, such as a neural network, and decides based on the function's output given its percepts. There is no knowledge base to query and no explicit inference.
>
> (b) Symbolic agents have strong reasoning capabilities and are interpretable, but are fragile in new settings (one explanation, from outside the lecture: their axioms cover only what the designer anticipated). Subsymbolic agents generalise well and need less knowledge engineering, but are hard to interpret. Their knowledge is tied to the world through percepts, which looks like better grounding than hand-written axioms, but perceiving the world through data is not trivial.
>
> (c) Onnes leaves this open; the arguments are from outside the lecture. In favour: an LLM is subsymbolic inside (learned parameters) yet reasons in symbols on the outside (language, code, written chains of reasoning), so it might offer the generality of learning together with something like explicit reasoning. Against: its reasoning has no guarantee of following from what it knows, unlike an inference engine, and it is as hard to interpret as other neural networks.

> [!exam]- Onnes asks whether agentic AI is "AI agents in a multi-agent setting". (a) Describe one LLM-based agent in an agentic AI system in terms of sensors, agent program, actuators and environment. (b) Why does this framing matter for the key question of multi-agent systems? (c) Onnes pairs the autonomous agent with a single AI agent and the agentic workflow with agentic AI. Are they two opposite approaches?
> **Key points:** sensors: incoming text; program: LLM plus harness; actuators: tool calls, text, messages; environment: users, tools and the other agents; key question: what dynamics emerge, and knowing how each agent decides helps hypothesise about them; autonomous agent: the agents govern the workflow (one AI agent with tools); agentic workflow: the workflow governs the agents (several agents around an orchestrator); Onnes leaves the question open, one reading: agentic AI is built from AI agents.
>
> (a) Onnes leaves the parts blank; one defensible filling: the sensors are whatever text reaches the agent (user messages, tool results, messages from the orchestrator and other agents); the agent program is the LLM with its harness (prompt, memory, planning, guardrails); the actuators are tool calls, generated text and messages to other agents; the environment is the user, the tools and files, and the other agents.
>
> (b) If agentic AI is a multi-agent system, the key question of multi-agent systems applies to it: what dynamics can emerge between agents? Understanding how each agent decides, by logical inference, by expected utility or by a learned function, helps form hypotheses about those dynamics. (An addition from outside the lecture: since the other agents are part of each agent's environment and it cannot fully observe or predict them, that environment is partially observable and nondeterministic from its point of view.)
>
> (c) In the autonomous agent the workflow is governed by the agents, pictured as a single AI agent with its tools; in the agentic workflow the workflow governs the agents, pictured as agentic AI, several agents around an orchestrator. Onnes asks whether these are opposites and does not answer directly. A reading that fits her closing framing: the single AI agent is the building block, and agentic AI is several AI agents in a multi-agent setting with an orchestrator, so they are not opposites, because one is built from the other.

> [!exam]- Multiple choice (one answer): A knowledge base KB entails a sentence α if and only if... (A) α can be derived from KB in one inference step (B) α is true in all worlds where KB is true (C) α is true in at least one world where KB is true (D) KB is true in all worlds where α is true
> **Key points:** B.
>
> **B.** This is the definition of entailment. A describes a particular proof, which is one way to show entailment; C only says α is possible given KB; D reverses the direction (α entails KB).

> [!exam]- Multiple choice (one answer): Which problem is described by "specifying all exceptions is not feasible"? (A) The frame problem (B) The grounding problem (C) The qualification problem (D) Partial observability
> **Key points:** C.
>
> **C.** The qualification problem. The frame problem is that what remains unchanged is not represented; grounding asks whether what is in the KB is true in the world; partial observability is being unable to represent the environment fully.

> [!exam]- Multiple selection (select all that apply): Which statements about Onnes's lecture are correct? (A) Decision theory combines probability theory and utility theory (B) Theorem proving can be more efficient than model checking because a proof can ignore irrelevant propositions (C) Subsymbolic agents are interpretable but fragile in new settings (D) In a knowledge-based agent, the inference engine holds domain-specific content
> **Key points:** A and B.
>
> **A and B.** C describes symbolic agents; subsymbolic ones generalise well but are hard to interpret. D is reversed: the knowledge base holds domain-specific content, the inference engine domain-independent algorithms.

## Flashcards

> [!card]- What is the key question of multi-agent systems, according to Onnes?
> What dynamics can emerge between agents?

> [!card]- Why does Onnes study how individual agents decide?
> It helps form hypotheses about the dynamics that emerge between agents.

> [!card]- How did Aristotle see thinking rationally?
> As following irrefutable reasoning processes.

> [!card]- Give Russell and Norvig's definition of a rational agent.
> One that acts to achieve the best outcome or, under uncertainty, the best expected outcome.

> [!card]- On the logical view, what is a rational decision?
> A conclusion about what to do that follows from given premises.

> [!card]- What are the two separated parts of a knowledge-based agent?
> A knowledge base and an inference engine.

> [!card]- Why separate the knowledge base from the inference engine?
> The same domain-independent engine works for any domain; only knowledge and goals change.

> [!card]- Sentences or axioms holding domain-specific content: which part of a knowledge-based agent?
> The knowledge base.

> [!card]- In a knowledge-based agent, which part is domain-independent?
> The inference engine (its algorithms).

> [!card]- Name the three things a knowledge-based agent is meant to do.
> Deduce the world state from percepts; track it efficiently; build plans guaranteed to reach its goals.

> [!card]- Why is the promise of guaranteed plans fragile for a knowledge-based agent?
> The guarantee holds only as far as the knowledge base matches the world.

> [!card]- What does the semantics of a logical language do?
> Gives sentences meaning with respect to possible worlds.

> [!card]- How does syntax differ from semantics in logic?
> Syntax says how to write sentences; semantics says in which worlds they are true.

> [!card]- Define entailment.
> KB entails α iff α is true in all worlds where KB is true.

> [!card]- Why does a KB containing only "Rain implies Wet" not entail Wet?
> It is also true in a world where it does not rain and the grass is dry.

> [!card]- What is logical inference?
> Applying the definition of entailment to derive conclusions.

> [!card]- How does model checking decide entailment?
> It enumerates all models and checks the sentence is true wherever KB is true.

> [!card]- Why does model checking scale badly?
> The number of worlds doubles with every proposition: $2^n$ for $n$ propositions.

> [!card]- Why can theorem proving be more efficient than model checking?
> A proof can ignore irrelevant propositions, however many there are.

> [!card]- What are the three steps of planning by inference?
> Build a sentence of initial state, actions and goal; give it and the KB to a solver; distil the plan from the model.

> [!card]- What does planning by inference need in order to work?
> A carefully constructed knowledge base.

> [!card]- What is the knowledge representation challenge, in Onnes's words?
> Representing all relevant aspects of the environment needed to decide, but no more.

> [!card]- What is the frame problem?
> What remains unchanged by an action is not represented.

> [!card]- What is the qualification problem?
> Specifying all exceptions to a rule is not feasible.

> [!card]- How do the frame problem and the qualification problem differ?
> Frame: what an action leaves unchanged. Qualification: the exceptions to what an action does.

> [!card]- Why does the frame problem make logical planning hard?
> Without axioms for what stays unchanged, the agent cannot derive that facts still hold after acting.

> [!card]- Why does the qualification problem persist however careful the designer is?
> The exceptions to a rule about actions never run out.

> [!card]- Define a belief state, in Onnes's wording.
> A representation of the set of all possible current states of the world.

> [!card]- Why does an agent keep a belief state instead of a single state?
> It perceives only part of the world, so several states fit its percepts.

> [!card]- What question does the grounding problem ask?
> How do we know what is in the agent's KB is true in the real world?

> [!card]- Which two candidate links between mind and world does Onnes raise for grounding?
> The agent's sensors and learning rules.

> [!card]- Name the two sources of uncertainty an agent must handle.
> Partial observability and nondeterminism.

> [!card]- Why do partial observability and nondeterminism rule out guaranteed plans?
> The agent does not know exactly where it starts, and actions may not have the planned effect.

> [!card]- On what does the rational decision depend under uncertainty (Russell and Norvig)?
> The relative importance of goals and the likelihood and degree they will be achieved.

> [!card]- What does probability theory represent for a decision-making agent?
> Degrees of belief in relevant sentences.

> [!card]- What does utility theory represent for a decision-making agent?
> Preferences between possible outcomes of plans.

> [!card]- What is decision theory?
> Probability theory plus utility theory.

> [!card]- State the maximum expected utility principle.
> An agent is rational iff it chooses the action with the highest expected utility, averaged over outcomes.

> [!card]- With utilities fixed, what can still change an expected-utility agent's decision?
> Its beliefs: the probabilities of the outcomes.

> [!card]- In probabilistic inference, what does the knowledge base become?
> A probability distribution.

> [!card]- How does a probabilistic agent compute queries?
> With Bayes' rule and the other rules of probability.

> [!card]- Why is a probabilistic agent still a symbolic agent?
> It still queries a knowledge base; only the knowledge becomes degrees of belief.

> [!card]- In symbolic AI, what is reasoning?
> Inference in a knowledge base.

> [!card]- Name the two challenges of making rational decisions with symbolic agents.
> Representing the environment well enough; finding efficient inference that yields workable plans.

> [!card]- How does a subsymbolic agent represent knowledge?
> Implicitly, in numerical parameters or distributed patterns learned from data or experience.

> [!card]- How does a subsymbolic agent decide?
> By the output of a learned function, such as a neural network, given its percepts.

> [!card]- Why might subsymbolic agents have better grounding than symbolic ones?
> Their knowledge is learned from percepts rather than written by a designer.

> [!card]- What are the strengths of symbolic agents?
> Strong reasoning capabilities and interpretability.

> [!card]- What is the weakness of symbolic agents?
> They are fragile in new settings.

> [!card]- What are the strengths of subsymbolic agents?
> They generalise well and need less knowledge engineering.

> [!card]- What is the weakness of subsymbolic agents?
> They are hard to interpret.

> [!card]- What open question does Onnes ask about LLMs and hybrid agents?
> Are LLMs the step needed to combine symbolic and subsymbolic approaches?

> [!card]- What open question does Onnes ask about agentic AI?
> Is agentic AI AI agents in a multi-agent setting?

> [!card]- How does an autonomous agent differ from an agentic workflow?
> Autonomous: the agents govern the workflow. Agentic workflow: the workflow governs the agents.

> [!card]- In Onnes's pairing, what goes with the autonomous agent and what with the agentic workflow?
> Autonomous agent: a single AI agent with tools. Agentic workflow: agentic AI, several agents with an orchestrator.

> [!card]- What sits in the reasoning loop of Onnes's BDI picture of a symbolic agent's mind?
> Goals, beliefs, intentions and a plan library feeding a reasoning step.

> [!card]- True or false: a knowledge base entails α if α is true in at least one world where the knowledge base is true.
> **False.** α must be true in all worlds where the knowledge base is true.

> [!card]- True or false: the frame problem is that specifying all exceptions to a rule is not feasible.
> **False.** That is the qualification problem; the frame problem is about what stays unchanged.

> [!card]- True or false: decision theory is probability theory plus utility theory.
> **True.** Probability gives degrees of belief, utility gives preferences over outcomes.

> [!card]- True or false: subsymbolic agents are interpretable but fragile in new settings.
> **False.** That describes symbolic agents; subsymbolic ones are hard to interpret.

> [!card]- True or false: model checking enumerates all possible models to decide entailment.
> **True.** It checks the sentence in every model where the knowledge base is true.

> [!card]- Multiple selection: which are sources of uncertainty for an agent? (A) Partial observability (B) Nondeterminism (C) The frame problem (D) Utility theory
> **A and B.** C is a representation problem; D is a tool for handling uncertainty.

> [!card]- Multiple selection: which describe subsymbolic agents? (A) Knowledge learned from data (B) Decide by inference in a knowledge base (C) Map percepts to actions with learned functions (D) Generalise well
> **A, C and D.** B describes symbolic agents.

> [!card]- Multiple selection: which belong to the knowledge base of a knowledge-based agent? (A) Axioms (B) Domain-specific content (C) Domain-independent algorithms (D) Sentences
> **A, B and D.** Domain-independent algorithms form the inference engine.

## Links

- **Course:** [[AGAI - Overview|Course overview]]
- **Earlier lectures:** [[AGAI-L06b - What Would Make a Chatbot an Agent]] (body and mind, BDI, CAES, autonomous agent against agentic workflow), [[AGAI-L01 - Agents, Multiagent Systems and Agentic AI]] (agent definitions, LLM agents)
- **Book notes:** [[AGAI-Book Ch2 - Intelligent Agents]] (rational agents, utility-based agents and expected utility)
- **Concepts:** [[Knowledge-Based Agent]], [[Rational Agent]], [[Intelligent Agent]], [[Belief State]], [[Partial Observability]], [[BDI Model]], [[CAES Model]], [[LLM Agent]], [[Multi-Agent System]]
- **Source:** Agentic Artificial Intelligence, Lecture 7 part 1, Annet Onnes, "How do agents decide?", guest lecture, 17 November 2026
- **Works cited:** S. Russell and P. Norvig, *Artificial Intelligence: A Modern Approach*, chapter 7 (logical agents) and chapter 13 (quantifying uncertainty).
