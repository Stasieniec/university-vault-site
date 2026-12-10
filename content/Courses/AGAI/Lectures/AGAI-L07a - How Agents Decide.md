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
> How does an agent decide what to do? A symbolic (knowledge-based) agent decides by logical inference over a knowledge base, which works only as far as the knowledge base matches the world: the frame problem, the qualification problem and grounding show why it never fully does. Under uncertainty the agent picks the action with the highest expected utility given its belief state. A subsymbolic agent learns its knowledge from data and maps percepts straight to actions. Whether LLMs combine the two is left open.
>
> Guest part by Annet Onnes. On the final it belongs to the reasoning topic, whose mock questions are all on LLM reasoning ([[AGAI-L07b - Reasoning in LLMs|Lecture 7b]]), so expect at most one multiple-choice question from this part, on its core definitions: knowledge base and inference engine, entailment, model checking and theorem proving, the frame and qualification problems, belief state, the maximum expected utility principle, symbolic against subsymbolic agents.

## The question: what do decisions tell us about multi-agent dynamics?

The key question of multi-agent systems is **what dynamics can emerge between agents**. Knowing how each agent decides helps form hypotheses about what happens when many of them interact.

Onnes also asks: **"Agentic AI or AI agent: two opposite approaches or not?"** In an **autonomous agent** the workflow is governed by the agents; in an **agentic workflow** the workflow governs the agents. She leaves it open.

## Rational decisions as logic

On the classical view (Aristotle), thinking rationally means following irrefutable reasoning processes. So **a rational decision is a conclusion about what to do that follows from given premises**, and logic is the tool for reaching it.

> [!definition] Rational agent (Russell and Norvig)
> "A **rational agent** is one that acts so as to achieve the best outcome, or when there is uncertainty, the best expected outcome."

Logic handles the first half; probability and utility handle the uncertainty clause.

## Knowledge-based agents

A **knowledge-based** (symbolic) agent (see [[Knowledge-Based Agent]]) uses logic to be rational. Its central design choice is to **separate the knowledge base from the inference engine**:

- The **knowledge base (KB)** consists of **sentences**, also called **axioms**: statements in a formal language about the world. This is **domain-specific content**.
- The **inference engine** holds **domain-independent algorithms** that work out what follows from the sentences. The agent **queries** what it knows to figure out what to do.

Why separate them: the designer "only" needs to specify **what the agent knows and what its goals are**, and the same inference engine works for any domain. The scare quotes matter: writing down what the agent knows is the hard part.

Done well, a knowledge-based agent can (1) **deduce**, to the extent possible, **the state of the world** from its **percept history**; (2) **keep track** of the world efficiently, without going back through the whole percept history; (3) use **logical inference** to construct **plans** that are **guaranteed** to achieve its **goals**. The guarantee is only as good as the knowledge base (see Representing the world).

## Logic: syntax, semantics and entailment

- **Syntax**: the rules for writing sentences.
- **Semantics**: gives sentences meaning **with respect to possible worlds** (also called models): in which worlds a sentence is true.
- **Entailment**: one sentence **follows logically** from another.

> [!definition] Entailment
> A knowledge base KB **entails** a sentence $\alpha$, written $KB \models \alpha$, if and only if $\alpha$ is true in **all worlds where KB is true**.

**Logical inference** is applying the definition of entailment to derive conclusions; the algorithms that do it are the **inference engines**.

> [!example] Example from outside the course material
> KB: "if it rains, the grass is wet" and "it rains". Of the four worlds over rain and wet grass, KB is true only in the one where it rains and the grass is wet, so KB entails "the grass is wet". A KB with only the rule does not: it is also true in a world with no rain and dry grass.

## Inference engines

- **Model checking** enumerates all possible models and checks that the sentence is true in every model in which KB is true: the definition applied by brute force.
- **Theorem proving** searches for a **proof**, a chain of inference steps from the KB to the query. "Finding a proof can be more **efficient** because the proof can ignore irrelevant propositions, no matter how many of them there are."

## Planning by inference

Construct a sentence with the **initial state**, the **possible actions** and the **goal**; present it with the KB to an **inference engine** (a solver); **distil the plan** from the resulting model. This only works with **a carefully constructed knowledge base**.

## Representing the world

> [!definition] The knowledge representation challenge (Onnes)
> Representing **all relevant** aspects of the agent's environment needed for an agent to decide, but **no more**.

Axioms must **generalise**: they describe in general terms how actions change the world. Two things resist this (examples from outside the course material):

- **The frame problem: what remains unchanged is not represented.** "Moving to the kitchen puts the robot in the kitchen" says nothing about the lights, so after moving the agent can no longer conclude the lights are on.
- **The qualification problem: specifying all exceptions is not feasible.** "Turning the key starts the car" fails with a flat battery, an empty tank, a broken starter, and so on without end.

The frame problem is about what an action **leaves unchanged**; the qualification problem is about the **exceptions** to what an action does. Designers must use **good judgement** about how detailed the model is.

The agent perceives only part of the world, so it keeps a **belief state**:

> [!definition] Belief state (Onnes's wording)
> A representation of the **set of all possible current states** of the world.

### Grounding

**How do we know that what is in the agent's KB is true in the real world?** Onnes offers two candidate connections between the "mind" and the world, as questions: **the agent's sensors**, or **learning rules**. Valid inference from a KB that does not match the world still gives wrong conclusions.

## Deciding under uncertainty

Real agents need to handle **uncertainty**, for two reasons:

- **[[Partial Observability|Partial observability]]**: the agent is unable to represent the environment fully.
- **Nondeterminism**: an action will not always have the planned effect.

So a guaranteed plan usually does not exist. Russell and Norvig: "The right thing to do, the **rational decision**, therefore depends on both the relative importance of various **goals** and the **likelihood** that, and degree to which, they will be achieved."

- **Probability theory** represents and reasons about **degrees of belief** in relevant sentences.
- **Utility theory** represents and reasons about **preferences** between the possible **outcomes** of plans.

> [!definition] Decision theory and the maximum expected utility principle
> **Decision theory = probability theory + utility theory.**
>
> **Maximum expected utility (MEU) principle:** "An agent is rational if and only if it chooses the action that yields the highest expected utility, averaged over all the possible outcomes of the action."

So an agent **decides depending on the probabilistic predictions about action outcomes, given the belief state**. In symbols (standard form):

$$EU(a \mid b) = \sum_{s'} P(s' \mid a, b)\, U(s'), \qquad a^* = \arg\max_a EU(a \mid b)$$

where $b$ is the belief state, $s'$ a possible outcome of action $a$, $P$ its probability and $U$ its utility. In words: weight each outcome's utility by its probability, sum, and pick the action with the largest sum.

> [!example] Example from outside the course material: taking an umbrella
> Rain has probability 0.3. Utilities: umbrella and rain 7, umbrella and no rain 8, no umbrella and rain 0, no umbrella and no rain 10. $EU(\text{take}) = 0.3 \cdot 7 + 0.7 \cdot 8 = 7.7$ and $EU(\text{leave}) = 0.7 \cdot 10 = 7.0$, so it takes the umbrella. With rain at 0.1 it leaves it: same preferences, different beliefs.

**Probabilistic inference** makes the predictions: **the knowledge base is a probability distribution**, and the inference engine uses **Bayes' rule and other rules of probability to compute queries**.

## Taking stock: how symbolic agents decide

Symbolic AI agents **decide what to do through reasoning**: reasoning in symbolic AI is **inference in a knowledge base**. The two challenges: **representing the environment sufficiently well to reason about it**, and **finding efficient inference algorithms that result in workable plans**.

## Subsymbolic agents

Rational agents are not always symbolic. What decides between percepts and actions can also be **subsymbolic**:

> [!definition] Subsymbolic AI agents (Onnes)
> - **Represent knowledge implicitly** by **learning from experience or data**: information is encoded in numerical parameters or distributed patterns, which are adjusted to improve performance.
> - **Map inputs to actions**: they often use learned functions, such as neural networks, to turn percepts into actions.
> - The agent **decides** based on the **output of its function** given some input (percepts about the state of the world).

There is no knowledge base and no explicit inference. The connection between "mind" and world is **based on percepts**, which looks like better grounding, but **perceiving the world through data is not trivial**.

## Hybrid agents

| | Symbolic | Subsymbolic |
|---|---|---|
| Knowledge | explicit, in a KB | implicit, learned |
| Decides by | inference | learned function |
| Strengths | strong reasoning, interpretable | generalises, less engineering |
| Weakness | fragile in new settings | hard to interpret |

"Less engineering" means less knowledge engineering: less hand-writing of axioms. Onnes asks: **are LLMs the step we needed to combine symbolic and subsymbolic approaches?** She leaves it open.

## What to be able to answer

- KB against inference engine: what each holds and why they are separated.
- Entailment; model checking against theorem proving.
- Frame against qualification problem; belief state; grounding.
- The two sources of uncertainty; decision theory; the MEU principle.
- Symbolic against subsymbolic agents.

## Exam questions

> [!exam]- Which statements about knowledge-based agents and logic are correct? Select all.
> (A) The knowledge base holds domain-specific sentences; the inference engine holds domain-independent algorithms. (B) A knowledge base entails α if α is true in at least one world where the knowledge base is true. (C) Theorem proving can be more efficient than model checking because a proof can ignore irrelevant propositions. (D) In a knowledge-based agent, the inference engine must be rewritten for each new domain.
>
> **Key points:** A and C.
>
> **A and C.** (B) False: α must be true in all worlds where the KB is true. (D) False: separating the two lets the same domain-independent engine work for any domain; only knowledge and goals change.

> [!exam]- Which problem is described by "specifying all exceptions is not feasible"?
> (A) The frame problem (B) The grounding problem (C) The qualification problem (D) Partial observability
>
> **Key points:** C.
>
> **C.** (A) The frame problem is that what remains unchanged is not represented. (B) Grounding asks whether what is in the KB is true in the world. (D) Partial observability is being unable to represent the environment fully.

> [!exam]- Which statements about deciding under uncertainty are correct? Select all.
> (A) Decision theory combines probability theory and utility theory. (B) By the MEU principle, an agent chooses the action whose most likely outcome is best. (C) Partial observability and nondeterminism are the sources of uncertainty an agent must handle. (D) A probabilistic agent's knowledge base is a probability distribution, queried with rules such as Bayes' rule. (E) Under uncertainty, a knowledge-based agent can still construct plans guaranteed to reach its goals.
>
> **Key points:** A, C and D.
>
> **A, C and D.** (B) False: it chooses the highest expected utility, averaged over all possible outcomes. (E) False: it does not know exactly where it starts, and actions may not have the planned effect.

> [!exam]- Which statements describe subsymbolic agents? Select all.
> (A) They represent knowledge implicitly, learned from data or experience. (B) They decide by logical inference in a knowledge base. (C) They map percepts to actions with learned functions such as neural networks. (D) They are interpretable but fragile in new settings.
>
> **Key points:** A and C.
>
> **A and C.** (B) describes symbolic agents. (D) describes symbolic agents too; subsymbolic ones generalise well but are hard to interpret.

> [!exam]- Open: a delivery robot with a knowledge base, then under uncertainty
> A delivery robot decides with a knowledge base. (a) Name the two parts of a knowledge-based agent and say what each holds. (2 points) (b) Its axiom "opening the door lets me into the office" fails when the door is locked, jammed, blocked, and so on. Which problem is this, and how does it differ from the frame problem? (2 points) (c) The robot believes the door is locked with probability 0.4. Forcing it gives utility 2 if locked and 10 if not; waiting gives 6 either way. What does a rational agent do, and by which principle? (2 points)
>
> **Key points:** KB of domain-specific sentences (axioms); domain-independent inference engine; qualification problem: listing all exceptions is infeasible; frame problem: what an action leaves unchanged is not represented; EU(force) = 6.8 > EU(wait) = 6, so force, by the maximum expected utility principle.
>
> (a) The knowledge base holds sentences (axioms) in a formal language about the world: domain-specific content. The inference engine holds domain-independent algorithms that work out what follows; the agent queries what it knows to decide what to do.
>
> (b) The qualification problem: specifying all exceptions to a rule is not feasible. The frame problem is about what an action leaves unchanged (for example, that opening the door does not move the parcel), which the axioms do not represent.
>
> (c) $EU(\text{force}) = 0.4 \cdot 2 + 0.6 \cdot 10 = 6.8$ and $EU(\text{wait}) = 6$. By the maximum expected utility principle, the rational agent chooses the action with the highest expected utility, averaged over all outcomes: it forces the door.

## Flashcards

> [!card]- Give Russell and Norvig's definition of a rational agent.
> One that acts to achieve the best outcome or, under uncertainty, the best expected outcome.

> [!card]- Sentences or axioms holding domain-specific content: which part of a knowledge-based agent?
> The knowledge base.

> [!card]- What does the inference engine of a knowledge-based agent hold?
> Domain-independent algorithms that work out what follows from the sentences.

> [!card]- Why separate the knowledge base from the inference engine?
> The same engine works for any domain; only knowledge and goals change.

> [!card]- Why is the promise of guaranteed plans fragile for a knowledge-based agent?
> The guarantee holds only as far as the knowledge base matches the world.

> [!card]- Define entailment.
> KB entails α iff α is true in all worlds where KB is true.

> [!card]- How does model checking decide entailment?
> It enumerates all models and checks the sentence is true wherever KB is true.

> [!card]- Why can theorem proving be more efficient than model checking?
> A proof can ignore irrelevant propositions, however many there are.

> [!card]- What is the knowledge representation challenge, in Onnes's words?
> Representing all relevant aspects of the environment needed to decide, but no more.

> [!card]- What is the frame problem?
> What remains unchanged by an action is not represented.

> [!card]- What is the qualification problem?
> Specifying all exceptions to a rule is not feasible.

> [!card]- How do the frame problem and the qualification problem differ?
> Frame: what an action leaves unchanged. Qualification: the exceptions to what an action does.

> [!card]- Define a belief state, in Onnes's wording.
> A representation of the set of all possible current states of the world.

> [!card]- What question does the grounding problem ask?
> How do we know what is in the agent's KB is true in the real world?

> [!card]- Name the two sources of uncertainty an agent must handle.
> Partial observability and nondeterminism.

> [!card]- What is decision theory?
> Probability theory plus utility theory.

> [!card]- What do probability theory and utility theory each represent for an agent?
> Probability: degrees of belief. Utility: preferences between outcomes.

> [!card]- State the maximum expected utility principle.
> An agent is rational iff it chooses the action with the highest expected utility, averaged over outcomes.

> [!card]- With utilities fixed, what can still change an expected-utility agent's decision?
> Its beliefs: the probabilities of the outcomes.

> [!card]- How does a subsymbolic agent represent knowledge?
> Implicitly, in numerical parameters or distributed patterns learned from data or experience.

> [!card]- How does a subsymbolic agent decide?
> By the output of a learned function, such as a neural network, given its percepts.

> [!card]- How do symbolic and subsymbolic agents differ in strengths?
> Symbolic: strong reasoning, interpretable. Subsymbolic: generalises, less knowledge engineering.

> [!card]- True or false: a knowledge base entails α if α is true in at least one world where the knowledge base is true.
> **False.** α must be true in all worlds where the knowledge base is true.

> [!card]- True or false: the frame problem is that specifying all exceptions to a rule is not feasible.
> **False.** That is the qualification problem; the frame problem is about what stays unchanged.

> [!card]- True or false: subsymbolic agents are interpretable but fragile in new settings.
> **False.** That describes symbolic agents; subsymbolic ones are hard to interpret.

> [!card]- Multiple selection: which are sources of uncertainty for an agent? (A) Partial observability (B) Nondeterminism (C) The frame problem (D) Utility theory
> **A and B.** C is a representation problem; D is a tool for handling uncertainty.

> [!card]- Multiple selection: which describe subsymbolic agents? (A) Knowledge learned from data (B) Decide by inference in a knowledge base (C) Map percepts to actions with learned functions (D) Generalise well
> **A, C and D.** B describes symbolic agents.

## Links

- **Course:** [[AGAI - Overview|Course overview]]
- **Earlier lectures:** [[AGAI-L06b - What Would Make a Chatbot an Agent]] (body and mind, BDI, CAES, autonomous agent against agentic workflow), [[AGAI-L01 - Agents, Multiagent Systems and Agentic AI]] (agent definitions, LLM agents)
- **Book notes:** [[AGAI-Book Ch2 - Intelligent Agents]] (rational agents, utility-based agents and expected utility)
- **Concepts:** [[Knowledge-Based Agent]], [[Rational Agent]], [[Intelligent Agent]], [[Belief State]], [[Partial Observability]], [[BDI Model]], [[CAES Model]], [[LLM Agent]], [[Multi-Agent System]]
- **Source:** Agentic Artificial Intelligence, Lecture 7 part 1, Annet Onnes, "How do agents decide?", guest lecture, 17 November 2026
- **Works cited:** S. Russell and P. Norvig, *Artificial Intelligence: A Modern Approach*, chapter 7 (logical agents) and chapter 13 (quantifying uncertainty).
