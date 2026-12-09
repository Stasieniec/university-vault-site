---
type: lecture
course: 5204AGAI6Y
week: 3
lecture: 6
date: 2026-11-12
book_sections: []
topics:
  - "[[Intelligent Agent]]"
  - "[[Intentional Stance]]"
  - "[[Agent-Based Modelling]]"
  - "[[BDI Model]]"
  - "[[CAES Model]]"
  - "[[LLM Agent]]"
  - "[[Rational Agent]]"
  - "[[Multi-Agent System]]"
status: complete
---


# AGAI-L06b: What Would Make a Chatbot an Agent

> [!abstract] In short
> Giovanni Sileno (UvA) asks whether a tool-using chatbot, marketed as "agentic AI", is an agent, and what would make it one. Agents are actors we ascribe intentions to (Dennett's intentional stance). Behaviour splits into executing a script, selecting it and modifying it (EXEC, SELECT, MODIFY).
>
> Beliefs and desires are not enough: an agent also needs intentions, a settled commitment reached by weighing choices and side effects (Bratman, BDI). Sileno's CAES model (commitments, abilities, expectations, susceptibilities) regroups this and maps onto a coding agent's harness. An "AI agent" is an LLM plus a harness; "agentic AI" orchestrates several agents.
>
> Feeds the final: component lists (weak agency, BDI, CAES), Dennett's stances, and short applications to a thermostat, a learning agent or a coding agent.

## The question: is a tool-using chatbot an agent?

"Agent" means different things across disciplines, from philosophy to the perceive-act loop of [[Intelligent Agent|Russell and Norvig]]; at the very least it is a metaphor. Sileno's guiding question:

> Is a tool-using chatbot (commonly marketed as "Agentic AI") an agent? If not, what would make it one?

He answers it by building the notion of agent from the ground up.

## Objects, events and actions

He starts from a common-sense ontology (an inventory of the basic kinds of things):

- **Objects** are relatively persistent entities that occupy a position in space (agents included).
- **Events** are to time what objects are to space: **objects : space = events : time**. Events involve objects, because they produce changes on them.
- **Actions** are events driven by agents; their completed forms are **acts**. Communication acts are **speech acts** (acts done by saying something, such as promising).

## Dennett's stances

Daniel Dennett describes three ways of interpreting an entity (see [[Intentional Stance]]):

- **Physical stance:** interpret it using physical laws. Where a billiard ball goes follows from how the cue strikes it.
- **Design stance:** interpret it by what it is supposed, or designed, to do. You read the time off a clock without knowing its mechanism. When the clock breaks, design-stance predictions fail and only the physical stance explains what it does.
- **Intentional stance:** interpret the entity as an agent.

> [!definition] Intentional stance (Dennett)
> Interpreting entities as **agents**, ascribing them **beliefs, desires, intentions** and *enough rationality* to do what they *ought to do* given those beliefs and desires.

We take this stance all the time: towards a child, a poker player, a cat whose posture says "I'm scared", whole countries ("the EU fears..."). It is a choice of description, as in Russell and Norvig's calculator caveat in [[AGAI-L01 - Agents, Multiagent Systems and Agentic AI|Lecture 1]]: "agent" is a tool for analysing systems.

## Objects, actors and agents

The stances give Sileno a three-way split:

- **Objects** are passive: they undergo changes due to others' actions. An apple.
- **Actors** are active: they produce changes. A volcano; the services of a software system, each acting on requests.
- **Agents** are actors **ascribed with intentions**. An erupting volcano is an actor; a fire spirit that erupts because it is angry is an agent.

The key word is *ascribed*: agency is attributed by an observer, as in the intentional stance.

### What intentions are in an artificial agent

Allen Newell ("The Knowledge Level") gives the minimal structure of an agent:

1. a **physical body**, with which it acts in the environment and is acted upon;
2. a **body of knowledge**, which works like a **memory**: what it knows, it keeps knowing;
3. a **set of goals**, knowledge of states of affairs it strives to realise. Goals are kept structurally apart from the rest of its knowledge, so they enter its behaviour in a distinct way.

Sileno reads this as a **body** that senses and acts plus a **mind** that controls it. He separates two notions:

- **Rationality** (compare [[Rational Agent]]) refers to **explicit reasons** weighed when taking a decision. It hints at verbalisation.
- **Intelligence**, "executing the correct action in a situation", generalises rationality and needs no verbalisation.

So his minimal artificial *intelligent* agent is a **body** sensing and acting in an environment, plus a **mind** controlling it that depends on some form of **memory** and some form of **purpose**, possibly implicit. Functionally, memory maps at least to **beliefs** and purpose to **desires**. Whether beliefs and desires are enough comes up under intentions below.

## Which things are agents?

Sileno lists cases without verdicts (an ant, a clock, a heart, a thermostat, a program) and gives Wooldridge and Jennings' criteria:

> [!definition] Weak agency (Wooldridge and Jennings)
> - **Reactivity:** perceives and responds to changes in its environment.
> - **Proactivity:** takes initiative driven by goals or intentions rather than simple input-output mapping.
> - **Autonomy:** operates without continuous external intervention.
> - **Social ability:** interacts with other agents to coordinate, compete, or negotiate.

One way to apply the criteria (our reading; Sileno gives no verdicts):

| Entity | Reactive | Proactive | Autonomous | Social |
|---|---|---|---|---|
| Clock | no | no | yes | no |
| Heart | yes | no | yes | no |
| Thermostat | yes | doubtful | yes | no |
| Ant, bee | yes | yes | yes | yes |
| Chatbot + tools | yes | via harness | in a task | among agents |

The two cases worth reasoning through:

- **Thermostat:** reactive (it switches the heating when the temperature changes) and autonomous (it runs alone). Its "goal", the set temperature, is a fixed input-output mapping, which is what proactivity excludes, so proactivity is doubtful. Not social. A borderline case.
- **Tool-using chatbot:** reactive to prompts and tool results, autonomous within a task. Its initiative comes from a goal stated in the prompt and the loop around the model, so its proactivity belongs to the harness (the software around the model, explained below). Social only when placed among other agents.

## Agent-based modelling

**Agent-based modelling (ABM)** studies a system by simulating its interacting agents (see [[Agent-Based Modelling]]). There are two main ways to specify their behaviour:

- **Cellular automata**, generally as **if-then rules**: each cell on a grid updates its state from its neighbours' states. In Rule 22, a cell becomes 1 if exactly one cell in its three-cell neighbourhood is 1. **Agent-oriented programming**, for example of BDI agents (beliefs, desires, intentions, explained below), is a more expressive approach in the same arena: rules over beliefs, desires and intentions.
- **Equations**, possibly differential (ODE or PDE: ordinary or partial differential equations), traditionally more associated with economics.

For **spreading dynamics** (how a disease or rumour spreads), the **topology** of who can interact with whom matters, which brings in **network science**.

### Approaches to ABM in game theory

Game theory has two traditional approaches (see [[AGAI-L02 - Game Theory and Population Dynamics|Lecture 2]]):

| | Classic | Evolutionary |
|---|---|---|
| Rationality | perfect | bounded, maybe non-rational |
| Cognition | anticipate, decide, act | replicative, maybe adaptive |
| Agents | few, different | many, similar |
| Tool | payoff matrix | [[Replicator Dynamics]] |

"Replicative" means strategies spread because agents copy what works, without anyone reasoning ahead. Sileno tentatively (with a question mark) calls this mimesis, imitation.

## A theatrical view of agency

A theatre metaphor separates three aspects of behaviour:

1. At a given time, the agent's behaviour follows a definite **script**: **EXEC** (the actor performs).
2. So at an earlier point the script was **selected**: **SELECT** (the director picks the play). SELECT presupposes a **repertoire** of scripts.
3. So earlier still, the script was **created** or **adapted** from a previous one: **MODIFY** (the playwright writes). MODIFY can come from external events, such as transcription errors acting as **mutation**.

SELECT and MODIFY are themselves scripts that are executed, and were once selected and modified, and so on **recursively**, down to some **hard-coded ground**.

### A layered view of action, including learning

```mermaid
flowchart LR
  BS((base script)) --> MOD[MODIFY]
  MOD --> REP((repertoire))
  REP --> SEL[SELECT]
  SEL --> SC((script))
  SC --> EX[EXEC]
  EX --> EF[effects]
  EF -.->|most effective script?| SEL
  EF -.->|rewrite a script?| MOD
```

Learning is feedback from the effects of execution, as in the learning agent of [[Agent Program|Russell and Norvig]]. Learning at the **SELECT** level asks which available script is most effective. Learning at the **MODIFY** level asks how to create or rewrite a script to be more effective.

To apply the view to an agent, ask three questions: what script runs now (EXEC), how it is chosen from a repertoire (SELECT), and how it is rewritten over time (MODIFY). Sileno poses them for example agents and leaves the answers open. One worked case (our answer):

> [!example] A Q-learning agent on a grid world, acting epsilon-greedily
> **EXEC:** the move made in the current cell. **SELECT:** [[Epsilon-Greedy Policy|epsilon-greedy]]: with probability $1-\varepsilon$ the move with the highest Q-value, otherwise a random one of the four. **MODIFY:** the [[Q-Learning]] update, which rewrites Q-values from rewards and so changes what SELECT prefers; once the policy is only applied, MODIFY is off. The level depends on what counts as the script: with single moves as scripts, Q-learning is learning at the SELECT level; with the whole policy as the script, each update is a MODIFY. The update and epsilon-greedy rules are the hard-coded ground.

## What today's "AI agents" are

The common definition: an **AI agent** is "an autonomous system where a LLM decides what to do next, which tools to use, and when the task is complete". Sileno calls this the recent common sense of the term, "but strictly speaking wrong".

The most fundamental architectural component handles the exchange with the LLM: a query comes in, the component prompts the LLM, the response goes back out. Intelligent behaviour, though, generally comes from an **orchestration** of several components, as in a simple coding agent harness:

```mermaid
flowchart LR
  Q[query] -->|1| O{orchestrator}
  O -->|3 reasoning prompt| RL[LLM: reasoning]
  RL -->|reasoning response| O
  O --> AL[LLM: action]
  IDE[IDE] -->|2 environment context| AL
  AL -->|4 action| IDE
```

$$\text{AI agent} \approx \underbrace{\text{LLM}}_{\text{the "brain"}} + \underbrace{\text{planning} + \text{memory} + \text{tool use} + \text{guardrails} + \dots}_{\text{the harness, or scaffolding}}$$

This is the [[LLM Agent]] of Lecture 1, with everything around the model called the **harness**. Sileno's point: agent research long predates LLMs, the "agentic AI" discourse mostly overlooks it, and its architectural insights show how to use LLMs well.

## Intentions: what beliefs and desires miss

### Bratman's chocolate

Is a belief-desire architecture enough? Michael Bratman:

> "Suppose I have a **fleeting craving** for a chocolate bar, one which induces a fleetingly **predominant desire** to eat one for dessert. [..] But then I **stop and reflect**, **recall** my dieting plans, and **resolve** to skip dessert. [..] I am inclined to say **I had no such intention**, for I was never appropriately settled in favor of such a dessert."

On a desire-belief account, an intention is a predominant desire plus a belief that it will lead to action (he briefly judged it would), so the craving would count as one. Bratman denies it: he was never *settled* on the dessert. Intention is a distinct mental state, **being settled on (committed to) a course of action**, and his earlier dieting plans are what overrode the desire.

### The BDI model

In symbolic AI, multi-agent systems and philosophy of action, beliefs, desires and intentions are three distinct mental states at three levels of practical reasoning (see [[BDI Model]]):

> [!definition] Beliefs, desires, intentions (BDI)
> - **Informational level:** what the agent **believes** to be the case in the world.
> - **Volitional level:** what the agent **desires** to be the case in the world.
> - **Deliberative level:** what the agent is **committed to** in the world.

> [!example] Toothache
> **Belief:** "my tooth has a cavity". **Desire:** "I want my tooth to be cured". **Intention:** "I am going to my dentist".

Committing to a conduct brings more than the desired outcome: the dentist also brings the drill and the bill. **Intention includes side effects besides the intent or goal.** Hence Sileno's architectural claim: an architecture that misses **intention deliberation** misses an (offline or online) **evaluation and weighing of possible choices**. (On our reading this is critical when side effects are costly or irreversible, as for an agent that can delete files.)

### Intent selection and plan selection

Following Georgeff and Rao, deliberation involves two selections:

- **Intent selection.** I may have several, possibly conflicting desires, and must prioritise which goal to advance. A donkey both hungry and thirsty, between hay and water, has to pick one first.
- **Plan selection.** For a given intent I may have several plans, and must prioritise which one to commit to. To get to the university: bike or tram?

Sileno flags a possible **categorial leap** between them: a goal may be about a **situation** (a state of the world), while a plan is always a **conduct** (a composite action). One fix is to read the goal as *achieving* the situation.

### Why it gets messy

Laid out in full, the BDI pieces form a tangle:

```mermaid
flowchart TB
  D["DESIRES, may conflict"] -->|intent selection| IN[INTENT]
  PL["PLANS, alternatives"] -->|plan selection| P[PLAN]
  D -.->|preferences| P
  PC["PERCEPTS, may conflict"] -->|belief revision| B[BELIEFS]
  B -.->|concrete form| IN
  B -.->|possible plans| PL
  subgraph INTENTION
    IN
    P
  end
```

- Intent selection resolves conflicting desires into one non-conflicting **intent**; plan selection picks one of the alternative plans. **Intention = intent + selected plan.**
- Desires set preferences about both the intent and the plans.
- Percepts can conflict too (one source says sunny, another rain) and must be resolved into consistent beliefs: **belief revision** (also studied as data fusion).
- Beliefs about the current world decide which plans are possible and how the intent translates concretely.

In Sileno's words it "rapidly becomes very messy", so he proposes a different template.

## CAES: commitments, abilities, expectations, susceptibilities

Sileno's **CAES model** (Boer and Sileno) regroups the BDI pieces: **commitments** (structural, contingent) take over desires and intent, **abilities** (skills, competences) take over plans and plan selection, **expectations** (structural, contingent) take over percepts and beliefs. A fourth component, **susceptibilities**, has no BDI counterpart. See [[CAES Model]].

> [!definition] CAES model (Boer and Sileno)
> - **Commitments:** what the agent *wants to achieve* in the world (intent selection).
> - **Abilities:** what the agent *can achieve* in the world, and *how* (plan selection).
> - **Expectations:** what the agent *knows about* the world (belief revision).
> - **Susceptibilities:** what the agent *is looking at* in the world, and *how* it responds to it (attention allocation).

```
      C                    E
      | intent             | belief
      | selection          | revision
 A ---*                    *--- S
 plan |                    ^  attention
 selection                 |  allocation
------v-------WORLD--------|------
    acts               perceives
```

Commitments (what) and abilities (how) meet in the action going out to the world. What comes in passes through susceptibilities (what the agent attends and reacts to) and is integrated into expectations.

"Structural" and "contingent" are not defined in the course material. A plausible reading (ours): standing commitments or expectations, against ones that arise from the situation.

### Applying CAES to a coding agent

Sileno maps the components onto the coding agent harness above:

- **Commitments:** the task ("fix the bug"), constraints ("preserve the API"), guardrail checks ("don't edit unrelated files"), completion criteria ("the bug is fixed and relevant tests pass").
- **Abilities:** a SKILL.md file explaining how to use the tools, the tools themselves, and the system running them.
- **Expectations:** the working state or context, memory, the code repository, retrieved evidence, or better, models of these.
- **Susceptibilities:** watchers and triggers, tool-result handlers, interrupts and escalation routing.

> [!example] A test fails
> 1. The failure is received and routed (**S**).
> 2. The context is updated (**E**).
> 3. What is the problem? Repair the bug (**C**).
> 4. Choose an available debugging skill (**A**).
> 5. And around again: a **problem-solving cycle**.

Some of this mapping can be done already, but it relies either on **low-level constructs**, for which there is no sufficiently interoperable declarative language yet, or on **higher-level directives**, where we don't know how the LLM will interpret them. (An illustration from outside the course material: a guardrail coded as a file-permission check is precise but system-specific; written in the prompt as "don't edit unrelated files", it is left to the model's reading.)

## Agentic AI

> [!definition] Agentic AI (common definition)
> An autonomous system that performs complex, multi-step tasks by **orchestrating** multiple computational tools, including language models (LLMs), to make decisions and execute a series of actions to reach a desired outcome.

Sileno: "again bad name". An AI agent is one agent with its tools; agentic AI coordinates several agents around an orchestrator, much like a [[Multi-Agent System|multi-agent system]]. Two opposite approaches:

- **Agentic workflow:** the workflow governs the agents. A fixed pipeline decides who does what and when.
- **Autonomous agent:** the agents govern the workflow, for example by autonomously improving their own harness.

His closing claim: "If we are seeking to create 'rational' agents, we cannot but expect to proceed towards CAES-like frameworks."

### Back to the question

Sileno gives no verdict. Putting his pieces together (our reading): a tool-using chatbot meets the minimal bar for an intelligent agent (tools as body, context as memory, the prompt as implicit purpose), and we can take the intentional stance towards it. As a rational, intentional agent it lacks a place for deliberation: explicit commitments, intent and plan selection that weigh choices and side effects, and susceptibilities that decide what it attends to. A harness built along CAES lines would supply them.

## What to be able to answer

- Dennett's stances; objects, actors, agents; Newell's agent; rationality against intelligence.
- Weak agency, applied to a thermostat and a chatbot.
- EXEC, SELECT, MODIFY and learning, applied to a Q-learning agent.
- Bratman's chocolate; the BDI levels; side effects; intent and plan selection; belief revision.
- CAES components and their BDI origins; the coding agent and failing test; the limits.
- AI agent against agentic AI; workflow against autonomous agent; is a chatbot an agent?
- The two ways to specify agents in ABM; classic against evolutionary game theory.

Full model answers are in the exam questions below.

## Exam questions

> [!exam]- Describe Dennett's three stances, with an example of each. How do they relate to Sileno's distinction between objects, actors and agents?
> **Key points:** physical stance: physical laws (billiard ball); design stance: what it was designed to do, fails when it breaks (clock); intentional stance: ascribe beliefs, desires, intentions and enough rationality (poker player, cat, countries); objects undergo changes, actors produce them, agents are actors ascribed intentions; agency is ascribed by an observer.
>
> In the **physical stance** we predict an entity from physical laws, as with a billiard ball struck by a cue. In the **design stance** we predict it from what it was designed to do: we read the time from a clock without knowing its mechanism. This holds only while it works; a broken clock is explained only physically. In the **intentional stance** we treat it as an agent, ascribing beliefs, desires and intentions and enough rationality to do what it ought to do given them, as with a poker player, a scared cat or a country.
>
> Sileno's ontology mirrors this. **Objects** are passive and undergo changes (an apple). **Actors** produce changes (a volcano, a software service). **Agents** are actors ascribed with intentions (a fire spirit erupting in anger). "Ascribed" is the key: something is an agent when an observer takes the intentional stance towards it, so "agent" is a tool for analysis.

> [!exam]- State Wooldridge and Jennings' four characteristics of weak agency. Use them to discuss whether a thermostat and a tool-using LLM chatbot are agents.
> **Key points:** reactivity: responds to changes; proactivity: initiative from goals beyond input-output mapping; autonomy: no continuous external intervention; social ability: coordinate, compete, negotiate; thermostat reactive and autonomous, proactivity doubtful, not social; chatbot reactive, autonomous within a task, proactivity from its harness, social only among agents.
>
> **Reactivity:** perceives and responds to changes in its environment. **Proactivity:** takes initiative driven by goals or intentions, rather than a simple input-output mapping. **Autonomy:** operates without continuous external intervention. **Social ability:** interacts with other agents to coordinate, compete or negotiate.
>
> A thermostat reacts to temperature changes and runs alone, but its "goal" (the set temperature) is a fixed input-output mapping, so proactivity is doubtful, and it is not social: a borderline case. A tool-using chatbot reacts to prompts and tool results and is autonomous within a task. Its initiative comes from the goal in the prompt and the loop around the model, so proactivity belongs to the harness. It is social only among other agents. So it partly meets weak agency; what would give it real goal-driven initiative is what BDI and CAES address.

> [!exam]- Explain Sileno's theatrical view of agency (EXEC, SELECT, MODIFY) and how learning fits in. Apply it to a grid-world agent that learns with Q-learning and acts epsilon-greedily.
> **Key points:** EXEC: behaviour follows a script; SELECT: the script was chosen from a repertoire; MODIFY: the script was created or adapted, possibly by mutation; SELECT and MODIFY are scripts too, down to a hard-coded ground; learning at SELECT: which script is most effective; at MODIFY: how to rewrite a script; Q-learning: EXEC the move, SELECT epsilon-greedy, MODIFY the Q update.
>
> At any time an agent's behaviour follows a definite script, as an actor follows a play (EXEC). That script was chosen earlier from a repertoire (SELECT), and before that it was created or adapted from a previous one (MODIFY), possibly by external events such as mutation. SELECT and MODIFY are scripts themselves, recursively, down to some hard-coded ground. Learning is feedback from the effects of execution: at the SELECT level it asks which available script is most effective, at the MODIFY level how to create or rewrite a script to be more effective.
>
> For the Q-learning agent: EXEC is the move it makes in its current cell. SELECT is epsilon-greedy: with probability $1-\varepsilon$ the move with the highest Q-value, otherwise a random one. MODIFY is the Q-learning update, which rewrites Q-values from rewards and so changes what SELECT prefers. The update and epsilon-greedy rules are the hard-coded ground.

> [!exam]- Why is a belief-desire architecture not enough for agency? Use Bratman's chocolate example, give the three BDI levels, and explain why intention deliberation matters for an artificial agent.
> **Key points:** a fleeting predominant desire plus a belief would count as an intention, but Bratman was never settled on it; intention is being settled on a course of action; informational (beliefs), volitional (desires), deliberative (commitments); intention includes side effects besides the goal; without deliberation, no weighing of choices; intent selection and plan selection.
>
> Bratman has a fleeting craving that briefly makes the desire for chocolate predominant, and judges it will lead him to act. Then he recalls his dieting plans and skips dessert. A desire-belief account says he had a fleeting intention; Bratman says he had none, because he was never settled in favour of it. Intention is a distinct state, a settled commitment, which a belief-desire architecture cannot represent.
>
> BDI has three levels: informational (what the agent believes is the case: my tooth has a cavity), volitional (what it desires: my tooth cured) and deliberative (what it is committed to: going to the dentist). Committing to a conduct brings side effects besides the goal (the drill, the bill). An architecture without intention deliberation never evaluates and weighs its possible choices, so side effects go unexamined. Deliberation has two steps: intent selection (which of possibly conflicting goals to advance) and plan selection (which plan for that intent to commit to).

> [!exam]- Describe Sileno's CAES model and apply it to a simple LLM coding agent, using the example of a failing test. What limits such a mapping today?
> **Key points:** commitments: what it wants to achieve (intent selection); abilities: what it can achieve and how (plan selection); expectations: what it knows (belief revision); susceptibilities: what it looks at and how it responds (attention allocation); coding agent: task and guardrails, skills and tools, context and repository, watchers and interrupts; S, E, C, A cycle; low-level constructs lack an interoperable language, higher-level directives are read unpredictably by the LLM.
>
> CAES regroups BDI. **Commitments** (from desires and intent) are what the agent wants to achieve, set by intent selection. **Abilities** (from plans) are what it can achieve and how, used in plan selection. **Expectations** (from percepts and beliefs) are what it knows about the world, kept up by belief revision. **Susceptibilities**, new, are what it looks at and how it responds, set by attention allocation.
>
> In a coding agent, commitments are the task, constraints ("preserve the API"), guardrails ("don't edit unrelated files") and completion criteria ("relevant tests pass"). Abilities are SKILL.md files, the tools and the system running them. Expectations are the context, memory, repository and retrieved evidence. Susceptibilities are watchers, triggers, tool-result handlers, interrupts and escalation routing. When a test fails, the failure is received and routed (S), the context is updated (E), the agent commits to repairing the bug (C) and picks a debugging skill (A), and the cycle repeats.
>
> The mapping relies either on low-level constructs, for which no sufficiently interoperable declarative language exists, or on higher-level directives, whose interpretation by the LLM we cannot know in advance.

> [!exam]- Distinguish an "AI agent" from "agentic AI", and the two opposite approaches to agentic AI. Is a tool-using chatbot an agent?
> **Key points:** AI agent: an LLM decides what to do next, which tools, when done (strictly speaking wrong, says Sileno); AI agent ≈ LLM + harness; agentic AI orchestrates several agents and tools towards an outcome; agentic workflow: workflow governs agents; autonomous agent: agents govern the workflow; chatbot meets the minimal definition but lacks deliberation; CAES-like frameworks.
>
> An AI agent is commonly an autonomous system where an LLM decides what to do next, which tools to use and when the task is complete; Sileno calls this strictly speaking wrong. Architecturally it is an LLM (the "brain") plus a harness of planning, memory, tool use and guardrails, and intelligent behaviour comes from orchestrating these. Agentic AI orchestrates multiple tools, including LLMs, to perform multi-step tasks: several agents around an orchestrator. In an agentic workflow the workflow governs the agents (a fixed pipeline); with autonomous agents the agents govern the workflow, for example by improving their own harness.
>
> Sileno leaves the verdict open. Putting his criteria together, a chatbot has a body of sorts (tools), memory (context) and an implicit purpose (the prompt), so it meets the minimal definition, and we can take the intentional stance towards it. It lacks what makes a rational, intentional agent: explicit commitments, intent and plan selection that weigh choices and side effects, and explicit attention. Building rational agents means moving towards CAES-like frameworks.

> [!exam]- Multiple choice (possibly several answers). Which describe evolutionary game theory, as opposed to classic game theory? (A) Bounded, possibly non-rational agents (B) Agents that anticipate, decide, then act (C) Many similar agents (D) Strategies that spread by imitation (E) A few agents, each different
> **Key points:** A, C, D.
>
> Evolutionary game theory has many similar, boundedly rational agents whose strategies spread by imitation, studied with replicator dynamics. Forward-looking anticipation (B) and a few different agents (E) are classic game theory.

## Flashcards

> [!card]- Complete the analogy: objects : space = ?
> Events : time.

> [!card]- Why does a broken clock show the limit of the design stance?
> Design predictions hold only while it works; once broken, only the physical stance explains it.

> [!card]- Give Dennett's definition of the intentional stance.
> Interpreting entities as agents, ascribing beliefs, desires, intentions and enough rationality to do what they ought to.

> [!card]- How do objects, actors and agents differ in Sileno's ontology?
> Objects undergo changes, actors produce changes, agents are actors ascribed with intentions.

> [!card]- In Sileno's ontology, what turns an erupting volcano from an actor into an agent?
> Ascribing it intentions, as with a fire spirit erupting because it is angry.

> [!card]- What are the three parts of an agent according to Newell?
> A physical body, a body of knowledge (memory), a set of goals.

> [!card]- How does Sileno distinguish rationality from intelligence?
> Rationality weighs explicit, verbalisable reasons; intelligence, doing the correct action in a situation, needs no verbalisation.

> [!card]- Name Wooldridge and Jennings' four characteristics of weak agency.
> Reactivity, proactivity, autonomy, social ability.

> [!card]- What distinguishes proactivity from reactivity in weak agency?
> Proactivity is initiative driven by goals or intentions; reactivity is responding to environmental changes.

> [!card]- Which weak-agency characteristic means operating without continuous external intervention?
> Autonomy.

> [!card]- Why is a thermostat's proactivity doubtful under weak agency?
> Its "goal", the set temperature, is a fixed input-output mapping.

> [!card]- What are the two main ways to specify agents' behaviour in agent-based modelling?
> Cellular automata (if-then rules) and equations (possibly ODEs or PDEs).

> [!card]- How does agent-oriented programming of BDI agents relate to cellular automata in agent-based modelling?
> It is more expressive, but in the same arena of rule-based behaviour.

> [!card]- In Sileno's theatrical view of agency, what do EXEC, SELECT and MODIFY stand for?
> Executing a script, selecting it from a repertoire, creating or adapting it.

> [!card]- Where does the EXEC-SELECT-MODIFY regress end, given that SELECT and MODIFY are scripts too?
> In some hard-coded ground.

> [!card]- What question does learning at the SELECT level ask?
> Which of the available scripts is most effective?

> [!card]- What question does learning at the MODIFY level ask?
> How do I create or rewrite a script to be more effective?

> [!card]- What does Bratman's chocolate example show about the desire-belief account of intention?
> A fleeting predominant desire is no intention: intention requires being settled on the action.

> [!card]- Name the three BDI levels and their mental states.
> Informational: beliefs. Volitional: desires. Deliberative: commitments (intentions).

> [!card]- Why does an intention include more than its goal, in the BDI model?
> Committing to a conduct brings side effects besides the intended outcome.

> [!card]- What does an architecture lose if it lacks intention deliberation, according to Sileno?
> The evaluation and weighing of possible choices.

> [!card]- What is intent selection (Georgeff and Rao)?
> Prioritising which of several, possibly conflicting goals to advance.

> [!card]- What is plan selection (Georgeff and Rao)?
> Prioritising which of several plans for an intent to commit to.

> [!card]- What categorial leap does Sileno flag between goals and plans?
> A goal may be about a situation; a plan is always a conduct, a composite action.

> [!card]- In the BDI picture, what does an intention consist of?
> The selected intent plus the selected plan.

> [!card]- Which process resolves conflicting percepts into consistent beliefs?
> Belief revision (also studied as data fusion).

> [!card]- What does CAES stand for?
> Commitments, abilities, expectations, susceptibilities.

> [!card]- Which process goes with each CAES component?
> Commitments: intent selection. Abilities: plan selection. Expectations: belief revision. Susceptibilities: attention allocation.

> [!card]- What are susceptibilities in the CAES model?
> What the agent is looking at in the world, and how it responds.

> [!card]- Which CAES component has no counterpart in BDI?
> Susceptibilities.

> [!card]- In the CAES failing-test cycle, what is the order of components?
> Susceptibilities, expectations, commitments, abilities, then around again.

> [!card]- Why is mapping CAES onto LLM harnesses hard today?
> Low-level constructs lack an interoperable declarative language; we can't predict how the LLM interprets higher-level directives.

> [!card]- What is an AI agent in the common definition Sileno calls "strictly speaking wrong"?
> An autonomous system where an LLM decides what to do next, which tools to use, and when the task is complete.

> [!card]- How does agentic AI differ from an AI agent?
> An AI agent is one agent with its tools; agentic AI coordinates several agents around an orchestrator.

> [!card]- How does an agentic workflow differ from an autonomous agent?
> In a workflow the workflow governs the agents; autonomous agents govern the workflow.

> [!card]- True or false: Bratman holds that an intention is a predominant desire plus a belief that it will lead to action.
> **False.** That is the desire-belief account he rejects; intention is being settled on a course of action.

> [!card]- True or false: in CAES, expectations take over the desires of BDI.
> **False.** Expectations take over percepts and beliefs; commitments take over desires.

> [!card]- True or false: in Sileno's theatrical view, SELECT and MODIFY are themselves scripts.
> **True.** They are executed, and were once selected and modified, recursively.

> [!card]- Multiple selection: which are characteristics of weak agency? (A) Reactivity (B) Rationality (C) Autonomy (D) Social ability (E) Proactivity
> A, C, D, E.

> [!card]- Multiple selection: which belong to an AI agent's harness? (A) Memory (B) The LLM (C) Guardrails (D) Tool use (E) Planning
> A, C, D, E. The LLM is the "brain" the harness surrounds.

## Links

- **Course:** [[AGAI - Overview|Course overview]]
- **Earlier lectures:** [[AGAI-L01 - Agents, Multiagent Systems and Agentic AI]] (agent definitions, LLM agents, ReAct), [[AGAI-L02 - Game Theory and Population Dynamics]] (classic and evolutionary game theory)
- **Concepts:** [[Intentional Stance]], [[BDI Model]], [[CAES Model]], [[Agent-Based Modelling]], [[Intelligent Agent]], [[Rational Agent]], [[Agent Program]], [[LLM Agent]], [[Multi-Agent System]]
- **Source:** Agentic Artificial Intelligence, Lecture 6 part 2, Giovanni Sileno (UvA), "From agents, to AI agents, to Agentic AI", guest lecture, 12 November 2026
- **Works cited:** D. Dennett, *The Intentional Stance* (1987). J. M. Zacks and B. Tversky, "Event structure in perception and conception", *Psychological Bulletin* 127(1), 3-21 (2001). A. Newell, "The Knowledge Level", *Artificial Intelligence* 18(1), 87-127 (1982). M. Wooldridge and N. R. Jennings, "Intelligent agents: theory and practice", *The Knowledge Engineering Review* 10(2), 115-152 (1995). M. Bratman, *Intention, Plans, and Practical Reason* (Harvard University Press, 1987). M. Georgeff and A. Rao, "Modeling rational agents within a BDI-architecture", KR'91 (1991). A. Boer and G. Sileno, "Anchoring Distributed Agency: Institutional Metaphors for Designing Large-Scale AI and AI Techniques for Running Institutions" (2026), https://arxiv.org/abs/1803.03407 (the arXiv id dates from the first version, March 2018; the 2026 version is a major revision). R. Bordini, J. F. Hübner and M. Wooldridge, *Programming Multi-Agent Systems in AgentSpeak using Jason* (Wiley). P. Bornet et al., *Agentic Artificial Intelligence*.
