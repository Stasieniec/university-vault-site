---
type: lecture
course: 5204AGAI6Y
week: 6
lecture: 12
date: 2026-12-03
book_sections: []
topics:
  - "[[Generative Agent-Based Modelling]]"
  - "[[Generative Agents]]"
  - "[[Simulation Validation]]"
  - "[[Agent-Based Modelling]]"
  - "[[Agent Memory]]"
  - "[[Multi-Agent System]]"
  - "[[LLM Agent]]"
status: complete
---

# AGAI-L12: Agentic Societies

> [!abstract] In short
> A guest lecture by Dimitris Michailidis (UvA): what happens when the agents of an agent-based model are LLMs, and when should we believe what such a simulated society does? A classic agent-based model gives each agent a simple rule; a generative one replaces the rule with an LLM acting from a persona written in text. Generative Agents added memory, retrieval, reflection and planning; Concordia made the environment partly generative with a Game Master; S³ and OASIS moved the idea onto social networks, up to a million agents.
>
> The second half asks whether any of this is useful. A persona is not a person: LLM agents come out too uniform, too stereotyped and too extreme. A simulation can reproduce the right aggregate with the wrong mechanism (equifinality), so the evidence has to match the claim, and the PIMMUR principles help make sure phenomena emerge instead of being hard-coded.
>
> It feeds the final exam (multiple choice and short open questions); there is no mock exam for it yet.

## A young field with many names

The field started officially in 2023 and has no established name: **agentic societies**, **generative agent-based modelling (GABM)** or **generative social simulation (GSS)**, and fancier, *in silico social science* or *homo silicus*. All mean [[Generative Agent-Based Modelling|simulating a society whose members are LLM agents]].

Why simulate artificial societies? **For fun** (life-simulation games), **to design better models** (agents that negotiate, cooperate and compete, as in [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems|Lecture 10]]), **for policy-making** (what would a different social media feed, or a universal basic income, do to people?) and **for research** on network phenomena such as information propagation.

## Before LLMs: simple rules, complex behaviour

An [[Agent-Based Modelling|agent-based model (ABM)]] specifies how individual agents behave and lets the system's behaviour emerge from their interactions. The classic example is **Schelling's model of segregation**. Each agent has a group (blue or red), a location on a grid and a **tolerance** $\tau$, and loops:

```
Agent (group: blue, location: (12,23), tolerance τ = 0.3)
  → Observation: neighbours = blue, red, red, red, blue
  → Behavioural rule: if share of other-group neighbours ≥ τ, move; otherwise stay
  → Action, which changes what the other agents observe
```

This agent sees 3 red neighbours out of 5, a share of 0.6 ≥ 0.3, so it moves. With $\tau = 0.3$ it is a demanding agent: it wants about 70% of its neighbours alike. Run with many agents, a mixed grid separates into single-colour regions, which grow as the demand for similar neighbours, $1-\tau$, grows. The striking result: wanting only about a third of one's neighbours to be alike ($1-\tau \approx 1/3$, i.e. $\tau \approx 2/3$) is already enough for segregation to arise. Nobody wants a segregated city; it emerges.

ABMs like this are **interpretable and controllable** (one-line rule; change $\tau$ and watch), **but simple**: real people do not choose where to live by one threshold.

## Large language models change the agent

A generative ABM keeps the loop (observation, decision, action) and swaps the decision: **from $f$ to $\pi$, from maths to text**. In symbols (notation added here):

$$\text{ABM: } a = f(o; \tau) \qquad\longrightarrow\qquad \text{generative ABM: } a \sim \pi_{\text{LLM}}(\cdot \mid \text{persona}, o)$$

with $o$ the observation and $a$ the action. The agent's character is now a **persona**, a text description of who it is, given to the LLM as its prompt:

> [!example] Two personas for the same model
> "You are a resident of Schelling City. You like to be **surrounded by like-minded people**, but you also like to listen to other opinions."
>
> "You are a resident of Schelling City. You like to be **challenged for your opinions**..."

Neither contains a threshold: the LLM turns the persona into behaviour from what it learned in human text.

Both this and Lecture 10's systems are [[Multi-Agent System|multi-agent systems]], with different ends. **Multi-agent orchestration** (as in Claude or ChatGPT) coordinates agents (an orchestrator, a search agent) **to tackle a specific task**. **Social simulation** gives agents roles (resident, grocer) that interact through a shared **environment**, **to generate different possible outcomes**.

## Social Simulacra (2022): one model writes a community

**Social Simulacra** prototypes online communities: what conversations would a forum's rules produce? **A single model (GPT-3) generates the whole simulation.**

From a few seed personas the designer writes, it generates many more **personas**, then posts and replies that reflect the community's goal, rules and moderator interventions. The designer observes the community, adapts the rules and re-generates it, and can run **what-if scenarios** (what if a troll appears?).

**Are the conversations believable?** People saw a generated and a real Reddit conversation and picked which was real. The full system was mistaken for the real one most often, ahead of a version without personas, then human-written conversations, then a version without the community description: removing the community description hurt believability most. This shows the conversations are plausible; it does not show that the simulated community behaves like a real one.

It already has **the building blocks of agentic societies**: **persona creation and conditioning**, **heterogeneous populations**, and **social interaction via text generation**, where the model's learned world becomes part of the simulation. What it lacks: **memory, interaction protocols, reflection**. Each generation is one shot, like the open-loop planner of the Coin House in [[AGAI-Lab03 - Reasoning, Memory and Tools|Lab 3]] (a plan written once and never revised).

## Generative Agents (2023): interactive simulacra

[[Generative Agents]] (Park et al., 2023) goes from a simulacrum to **interactive simulacra**: 25 agents in a sandbox town (called Smallville in the paper) who **sleep, work, talk, remember, make plans, form relationships and transmit information**. The goal is **believable behaviour**.

> [!definition] Generative agent (the architecture of Park et al., as summarised in the course)
> $$\text{agent} = \text{model} + \text{memory} + \text{retrieval} + \text{planning} + \text{reflection} + \text{environment}$$

```mermaid
flowchart LR
  PE[Perceive] --> MS[(Memory stream)]
  MS --> RT[Retrieve] --> RM[Retrieved memories] --> AC[Act]
  RM --> PL[Plan] --> MS
  RM --> RF[Reflect] --> MS
```

Planning and reflection read retrieved memories and write their outputs back into the stream.

### Memory: a stream with retrieval on top

The **memory stream** is a timestamped log of everything the agent observes ("22:48:20: desk is idle"). Why not summarise it into the prompt, one of the short-term memory strategies of [[AGAI-L08 - Tools, Memory and Planning|Lecture 8]] ([[Agent Memory]])? **There is too much memory to summarise**, and the context is **diverse**: relationships with other agents, input streams, actions, plans. So the agent needs **information retrieval on top of the memory stream**, the idea behind [[Retrieval-Augmented Generation|retrieval-augmented generation]] ([[AGAI-L09 - Agentic Retrieval|Lecture 9]]). Each memory $m$ is scored for the current query $q$, and the top memories go into the prompt.

> [!formula] Retrieval score in Generative Agents
> $$\text{score}(m \mid q) = \text{recency}(m) + \text{importance}(m) + \text{relevance}(m, q)$$

where:
- $\text{recency}(m)$: **exponential decay over the time steps**, so recent memories score high;
- $\text{importance}(m)$: an **LLM call rates the memory from 1 (mundane) to 10 (poignant)**;
- $\text{relevance}(m, q)$: the **cosine similarity** of the query's and the memory's embeddings (vectors representing meaning, see [[Dense Retrieval]]), $\frac{e_q \cdot e_m}{\lVert e_q \rVert\,\lVert e_m \rVert}$.

(Outside the course material: Park et al. write it as a weighted sum with all weights 1, after rescaling each term to $[0, 1]$; recency decays with the time since the memory was last retrieved, by a factor 0.995 per game hour.)

> [!example] Isabella: "What are you looking forward to the most right now?"
> The memory "Isabella is planning a Valentine's Day party at Hobbs Cafe" scores 0.91 (recency) + 0.63 (importance) + 0.80 (relevance) = 2.34, the highest, so it enters the prompt and Isabella answers that she looks forward to the party.

(An added explanation: each term covers a gap in the others. Relevance alone could surface an old memory that happens to match, recency alone would fill the prompt with "desk is idle", and importance keeps rare, significant events retrievable.)

### Reflection: higher-level memories

Klaus stores many observations, but how should they affect his behaviour? **Reflection** builds **higher-level memories**, like the long-term memory of earlier lectures but with more context:

```pseudo
Algorithm: Reflection (Generative Agents)
─────────────────────────────────────────
1. Retrieve the 100 most recent memories
2. LLM: generate 3 questions about the subjects in them
        e.g. "What topic is Klaus Mueller passionate about?"
3. For each question: embed it, retrieve relevant memories
4. LLM: generate high-level insights from the retrieved memories
        e.g. "Klaus Mueller is dedicated to research"
5. Store the reflections in the memory stream
```

Because reflections go back into the stream, they can be retrieved and **reflected upon** again, building a tree: observations at the bottom, "Klaus Mueller is dedicated to research" above them, "Klaus Mueller is highly dedicated to research" at the top. (Added here: unlike [[Reflexion]], there is no failure signal; reflection condenses observations into general statements.)

### Planning, reacting and dialogue

Without a plan, Klaus could do research all day and never prepare his party. **With planning, the agent creates a future sequence of actions**: an LLM call writes a **rough sketch of the day** ("Eddy will work on his music composition from 13:00 to 17:00"), and further calls **recursively decompose** it into shorter steps ("13:00: start by brainstorming some ideas").

Plans are **constantly adapted to observations**, much like [[ReAct]]. Each step the agent perceives, retrieves relevant memories and decides whether to **react**: if not, it continues the plan; if so, it **replans**. Then it acts, possibly by starting a dialogue.

> [!example] John and Eddy
> John comes home early, sees his son Eddy taking a walk and starts a conversation. Retrieved memories (Eddy is working on a music composition for class) let him ask: "Hey Eddy, how's the music composition project for your class coming along?" Eddy answers from his own memories plus the dialogue so far.

Dialogue is **information exchange, but also a state transition**: everything said is saved into the memory stream and can be acted on later. Dialogue **emerges through reactions**; nobody scripts it.

### Nudging and emergence

Two agents were nudged with one sentence each. **Sam:** "You are running for mayor." **Isabella:** "You are planning a Valentine's Day party at Hobbs Cafe." Nobody told them to talk, invite or campaign; models trained on human text find such interaction natural and choose to do it. What emerged:

- **Information diffusion:** word of Sam's candidacy spread through conversations, and many more agents knew of it by the end.
- **Relationship formation:** the **network density** (the share of possible pairs of agents who know each other) rose sharply.
- **Coordination:** invitations to the party were passed on, and 5 of the 12 invited came at the right place and time.

## Concordia (2023): the Game Master

In Generative Agents (Smallville, the "interactive simulacra") the world is game code with hard-coded rules, which does not generalise beyond a toy environment. **Concordia** makes the environment partly generative too: the **Game Master (GM)**, a Dungeon Master for agents (the referee of a tabletop role-playing game who decides what happens), **becomes an agent instead of software**.

> [!definition] The Game Master (Concordia)
> The GM **maintains a consistent state of the world**, **communicates the observable state to the agents**, **decides the effects of agents' actions on the state of the world**, and **resolves action conflicts**.

Agents send **action attempts**; the GM decides which events actually happen and sends each agent its observation.

### Memory as a set of components

A Concordia agent keeps a **memory** $m$ (the full log of its observations), from which its **working memory $z$** is summarised: **a set of components relevant for the current action**. Components are **predefined objects of memory whose types the modeller decides**: economic (possessions), psychological (mood, identity), physical (hunger, health). Their states are **natural-language statements** an LLM summarises from the memory; reflection or planning can be components too. Alice, a mayoral candidate, has components for her identity, her plan, the current observation and a call for action.

$$a_t \sim P\big(\cdot \mid f^a(z_t)\big), \qquad m_{t+1} = m_t + o_t, \qquad z_{t+1} \sim P\big(\cdot \mid f^z(m_t)\big)$$

where:
- $f^a$ turns the components into a prompt asking "what does a person such as I do in a situation such as this?"; the answer is the action $a_t$, sent to the GM;
- $o_t$ is the observation the GM returns, added to the memory;
- $f^z$ turns the memory into prompts asking "what kind of person am I? what kind of situation is this?", whose answers are the new component states.

(Outside the course material: the Concordia paper writes each component's update as $z^i_{t+1} \sim p(\cdot \mid f^i(z_t, m_t))$, so it also conditions on the current components.)

**Only components matter for action taking**: observations and memories are assumed to be integrated into them. An agent acts, then updates its components from the outcome. And **unlike RL** ([[Reinforcement Learning|reinforcement learning]]), an agent need not answer every observation with an action: it can gather several observations before acting.

### The GM is a generative agent

The GM has its own memory and components, describing the world. For each action it works out the state of the world, the event that results, what each player observes, and the effect on **grounded variables**, the exact quantities (money, possessions) it keeps and checks.

> [!example] Alice has €20
> **Alice:** "I spend €50." GM checks: money = €20. **Event:** "Transaction fails."
> **Alice:** "I spend €10." GM checks: money = €20. **Event:** "Transaction succeeds." **Grounded variable:** Alice's money = €10.
> The GM writes the transaction to the event stream and returns the new observation to Alice.

Without the check, an LLM narrating the world could let Alice spend money she does not have. A simulation can have **several GMs**, for example a ConversationGM, or a PhoneGM to schedule meetings.

**Resolving the timeline.** **Sequential:** one agent acts and the GM resolves it before the next (Alice at 8:00, then Bob at 8:05). **Quasi-simultaneous:** at 8:00 Alice and Bob both act and the GM resolves each, then the clock moves to 8:05; **the order of resolution within a time slot is randomised**, so nobody systematically acts first.

## A paradigm shift

What the modeller specifies changes. **ABMs:** the **behavioural rules** (if surrounded by dissimilar agents, move). **Reinforcement learning:** **what counts as a success** (reward functions, utilities; [[Reward Signal]]). **Generative agentic simulations:** LLMs are pre-trained on massive text, so **we no longer need utilities, rules, or any mathematical expression**. That is **extraordinarily powerful, yet also very dangerous**.

## Social networks: S³ and OASIS

Social networks add a **network, opinion formation and dissemination**. They are mostly text, so adding LLMs is easy, and there is plenty of real data to compare to. The aim: simulate real network dynamics (polarisation, echo chambers, information diffusion) and **interventions**.

### S³: the Social-network Simulation System

An **S³** (2023) agent has a **persona** (demographics, interests, connections), an **emotion** (calm, moderate, intense), an **attitude** (positive, negative) and a place in the follow **graph**, which dictates interactions and the flow of information. Its **memory pool** is curated instead of a full stream. It scores posts by **recency**, **relevance** (cosine similarity between agent and post) and **authenticity**, also called authority: who is the source? A mutual follower counts more than a one-way follow, which counts more than a platform recommendation.

S³ starts from real users (posts, bios, follow network), each becoming one agent whose profile and initial attitude an LLM infers. At each step an LLM updates emotion and attitude from what the agent sees, and the agent forwards a post, writes new content or stays idle.

**Evaluation** has two levels. *Individual:* predict each user's next emotion, attitude and repost and score against what the real user did. *Collective:* compare the simulated curves with the network's real evolution. But **many assumptions take place in evaluation**: "real" attributes such as a user's emotion are themselves inferred.

### OASIS: a million agents and a feed

**OASIS** (2024) scales from 25 agents to **1 million**, asking whether simulation outcomes hold up at large scale. The **platform becomes part of the simulation**: a social media platform with an **algorithmic feed**, which adds a new dimension, **exposure**: what an agent can react to depends on what the [[Recommender System|recommender]] shows it. OASIS reproduces, among other things, information propagation on X and the herd effect on Reddit (piling onto posts that already have upvotes). Separate modules (a time engine activating agents, an environment server holding the platform state, parallel LLM inference, a recommender picking each agent's feed) make the scale possible.

**Does scale matter?** The same 196 agents were simulated alone (196 users) and inside networks of 10,196 and 100,196 users: with more agents around, their opinions were more diverse and judged more helpful. **Does more scale mean more truth?** That stays open.

(Not presented in class: AgentSociety and "Homo Silicus" take such simulations into cities and economics.)

## From human to agent: where personas come from

So far personas were invented or inferred from posts. Better inputs:

**Surveys.** The American National Election Studies (ANES) give each respondent's demographics and "feeling thermometers" (0 to 100 warmth ratings) towards figures such as Joe Biden, which become a persona statement ("You are a strong Democrat..."). Surveys are **representative (mostly), large-scale, consistent and heterogeneous**. But a persona is still a **compressed description** of the person, and since respondents must answer every question, even ones they barely care about, **every answer can become a behavioural instruction**.

**Interviews.** *Generative Agent Simulations of 1,000 People* (2024) used two-hour interviews whose **transcript serves as the agent's memory**, and compared the agents' answers on surveys and experiments with the participants' own. Interviews give **richer individual grounding**, because people only talk about what they care about ("I didn't like him in the 90s, but I now think he was a good President"). But they are **smaller in scale, can be unrepresentative, and are still thematic**: you cannot ask about everything.

## What determines the outcome

1. **Foundation (LLM):** training data, model, capabilities, prompting.
2. **Agent design:** persona, goals, memory, retrieval, reflection, planning, components.
3. **Interaction structure:** social graph, who meets whom, dialogue, action space, information flow.
4. **Environment:** world rules or Game Master, states, observations, platform rules.
5. **Simulation mechanics:** time, scheduling, activation, scale, randomness.

All of them together, and more, shape the result.

## A persona is not a person

Could these toys model human behaviour well enough to test a social media algorithm or a tax system? The first obstacle: **conditioning an LLM on demographics does not guarantee human-like variety.**

**Flattening.** LLM-generated members of a group can become too similar to one another: $\text{Var}(\text{LLM group}) < \text{Var}(\text{human group})$.

**Essentialization.** Identities become too causally important: "You are a conservative" drives everything. In reality, person = identity + experience + personality + context + idiosyncrasy; in an LLM, person ≈ stereotype(identity).

**Matching means hides properties.** A simulated population can match a survey's averages while its responses have too little variation, its **regression relationships** (how answers depend on age, income and so on) differ from the real survey, small prompt changes alter the distribution, and rerunning the same prompt months later can change the results.

**Generative exaggeration.** Build political agents from a small ideological cue (a left-right leaning) or from rich personal data (username, biography, recent tweets). More context makes agents more ideologically consistent, but also **more polarised and more toxic than the real people**. The agents reconstruct a person from sparse information; they do not really simulate them.

**Homophily overestimation.** Homophily is the tendency to connect with similar others. LLM-generated social networks look realistic on aggregate structure (density, clustering), but they **overestimate homophily**: similarity matters too much in who connects to whom, most of all for political affiliation. **Matching metrics is not enough.**

## Evaluation, verification, validation

> [!definition] Evaluation, verification, calibration, robustness, validation
> - **Evaluation** (the umbrella term): a well-defined set of tests or metrics to determine whether the system adheres to specific criteria.
> - **Verification:** ensuring that the computerised model (the software) correctly implements our conceptual model and works without errors.
> - **Calibration:** choosing the parameters that best fit observed data.
> - **Robustness:** does the result survive different runs, models, prompts, settings?
> - **Validation:** ensuring that the model has sufficient accuracy **for its intended application**.

**A simulation can be correctly implemented, satisfy all of the first four, and still be an invalid model of humans.** (In the standard phrasing, verification asks "did we build the model right?" and validation "did we build the right model?".) There is no "valid simulation", only a **valid simulation for a specific purpose, under specific conditions** ([[Simulation Validation]]).

### What are we validating?

A simulation can be right or wrong at four levels: **representation** (persona construction), **individual** (the mechanism for decisions, attitudes, actions), **interactions** (the mechanisms for connections, information flow) and **macro-level outcomes** (polarisation, information propagation). **Accuracy at one level does not guarantee accuracy at another.** An agent may reproduce its person's survey answers very well, but what does it do among 1,000 others?

And **correct macro outcomes do not mean a correct mechanism**. This is **equifinality**: different mechanisms reaching the same end state. A simulation with a **homophily parameter** and one with a **recommender system** can replicate polarisation equally well; aggregate agreement cannot say which mechanism explains the real world. For LLM agents equifinality could be **unaddressable**, because we **cannot mechanistically falsify their components**. (An added explanation: in a classic ABM the mechanism is an explicit rule you can change or remove to test it; in an LLM agent the behaviour sits in the model's weights.) **Validation is an open question in agentic societies.**

### How validation is done today

A 2026 review finds five approaches: **human judgment** (people or LLMs judge **plausibility**: does it look real?); **known phenomena** (does polarisation emerge?); **other models** (compare with earlier models); **real data** (survey responses, real trajectories); and **internal consistency** (sensitivity analysis, multiple seeds).

| System | Validated by |
|---|---|
| Social Simulacra | human judgment |
| Generative Agents | human judgment, known phenomena |
| S³ | real data, other models |
| OASIS | known phenomena, internal consistency |

### Not all validation is equally strong

| Evidence | What it can support |
|---|---|
| Looks believable | "outputs are plausible" |
| Matches the average | "aggregate statistic reproduced" |
| Matches distributions | "population resembles target" |
| Matches individuals | "agent resembles specific people" |
| Matches dynamics | "temporal or social process reproduced" |
| Predicts held-out data | "generalises beyond fitted data" |
| Predicts an intervention | "may support counterfactual claims" |

**The evidence has to match the claim.** Only predicting the effect of an intervention starts to support claims about what a policy would do, and even then only "may".

### A minimal validation requirement

Validation is judged relative to what the simulation claims to be for:

- **Purpose alignment:** what exactly are we claiming? For "this model captures political polarisation", "generated posts look human" is bad validation; "polarisation dynamics match empirical data" is better.
- **External grounding:** what real-world evidence tests the claim? That the simulation produces polarisation is not enough: we need real data.
- **Robustness:** does the conclusion survive reasonable changes: random seed, temperature, prompt wording, LLM, network, population size?

## PIMMUR: making sure phenomena emerge

A simulated society is interesting only if its collective behaviour **emerges** from the agents instead of being **hard-coded** by the researcher. The **PIMMUR principles** (2026):

1. **Profile heterogeneity:** agents with diverse backgrounds, avoiding the artifacts of a single model's distribution.
2. **Interaction (agency):** agents communicate directly or indirectly and react to the specific actions of others, or to an environment others shaped, instead of to statistical aggregates provided by the researcher.
3. **Memory (persistent state):** agents keep and update internal states across time.
4. **Minimal control:** agents get only the essential environmental context and action space, minimising **demand characteristics** (cues that tell participants what behaviour is expected), so collective behaviour comes from the agents themselves.
5. **Unawareness:** agents do not know the experimental hypothesis, design or evaluation criteria; otherwise they adjust their behaviour to perceived expectations. An agent told "this is a study of echo chambers" may produce one.
6. **Realism:** claims that the AI's emergent behaviour resembles real human dynamics need empirical data from real human societies as the reference, instead of simplified theoretical models.

## Useful, but for what?

How much validation a simulation needs depends on its use, along a line from **exploration** (less validation required) to **decision-making** (strong validation required): world building, hypothesis generation, design prototyping, platform stress tests, exploratory counterfactuals, scientific explanation, policy prediction, replacing human experiments. Agentic societies can generate believable societies and reproduce some human behaviour, but cannot (yet) fully predict real societies and interventions.

## What to be able to answer

- Schelling's model and $\tau$; ABM against generative ABM; orchestration against simulation; what the modeller specifies in ABMs, RL and generative simulations.
- Generative Agents' retrieval, reflection and planning; Concordia's Game Master, grounded variables and timelines; what Social Simulacra, S³ and OASIS add.
- Survey against interview personas, and the persona failure modes.
- Verification against validation, equifinality, which evidence supports which claim, the PIMMUR principles, exploration against decision-making.

Full model answers are in the exam questions below.

## Exam questions

> [!exam]- (a) Give the generative-agent architecture of Generative Agents and explain the role of the memory stream. (b) Explain the three terms of the retrieval score and why each is needed. (c) Describe the reflection procedure and explain why reflections are stored back in the memory stream.
> **Key points:** agent = model + memory + retrieval + planning + reflection + environment; the memory stream logs every observation with a timestamp, too large and diverse to summarise, so retrieval on top; score = recency (exponential decay over the time steps) + importance (LLM rates 1 to 10) + relevance (cosine similarity of query and memory embeddings); reflection: 100 recent memories, 3 questions, retrieve per question, insights, stored so they can be reflected upon (a tree).
>
> (a) The generative-agent architecture is model + memory + retrieval + planning + reflection + environment. The memory stream is a timestamped log of everything the agent perceives, including object states ("desk is idle") and its own actions, plans and conversations. It is too large to summarise into the prompt and its contents are diverse (relationships, plans, observations), so at each decision the agent retrieves the most useful memories and acts on those.
>
> (b) Each memory gets score = recency + importance + relevance. **Recency** is an exponential decay over the time steps, so the agent stays anchored in the present. **Importance** is an LLM rating from 1 (mundane) to 10 (poignant), so rare significant events (a party invitation) are not drowned by routine ones. **Relevance** is the cosine similarity between the embeddings of the query and the memory, so the memories fit the current situation. With only relevance, a matching but outdated memory could win; with only recency, the prompt would fill with trivia; importance keeps significant events retrievable.
>
> (c) Reflection retrieves the 100 most recent memories, asks the LLM for three questions about their subjects ("What topic is Klaus Mueller passionate about?"), embeds each question and retrieves relevant memories, then asks the LLM for high-level insights ("Klaus Mueller is dedicated to research"). The insights are stored in the memory stream, so they can be retrieved for decisions and can themselves be reflected upon, building a tree of increasingly abstract memories above the raw observations.

> [!exam]- In Concordia, (a) what is the Game Master and what is it responsible for? (b) Alice, who has €20, says "I spend €50" and later "I spend €10". Explain what the Game Master does in each case and why grounded variables are needed. (c) Contrast sequential and quasi-simultaneous timeline handling.
> **Key points:** the GM is itself a generative agent, like a Dungeon Master; maintains a consistent world state, communicates observable state, decides effects of actions, resolves conflicts; checks the grounded variable money: €50 fails, €10 succeeds and money becomes €10, written to the event stream, observation returned; an LLM narrator alone could break consistency; sequential: one agent acts and is resolved at a time; quasi-simultaneous: all act in a time slot, resolved in random order, then the clock advances.
>
> (a) The Game Master is the environment turned into a generative agent, like a Dungeon Master for agents. Agents send it action attempts; it maintains a consistent state of the world, communicates the observable state to the agents, decides the effects of their actions on the world, and resolves conflicts between actions. For each action it determines the state of the world, the event that results, the observation players make of it and the effect on grounded variables. In Generative Agents, by contrast, the world was hard-coded game code.
>
> (b) For "I spend €50" the GM checks the grounded variable money = €20, so the event is "Transaction fails". For "I spend €10" the check passes, the event is "Transaction succeeds", and Alice's money becomes €10. The GM writes the transaction to the event stream and returns the new observation to Alice. Grounded variables are exact quantities the GM keeps and checks; without them an LLM narrating the world could let Alice spend money she does not have, and the simulated world would become inconsistent.
>
> (c) Sequential: Alice acts at 8:00 and the GM resolves it, then Bob acts at 8:05 and the GM resolves it, one at a time. Quasi-simultaneous: at game clock 8:00 both Alice and Bob act and the GM resolves each action; then the clock advances to 8:05. The order of resolution within a time slot is randomised, so no agent systematically gets the first move.

> [!exam]- A team simulates a social network with LLM agents and finds that its simulation reproduces the level of polarisation measured on a real platform. They conclude that the platform's recommender system causes polarisation. (a) Is this conclusion justified? Use the levels of validation and the notion of equifinality. (b) Why may this problem be harder for LLM agents than for classic ABMs? (c) What would the minimal validation requirement ask of them?
> **Key points:** no; matching a macro outcome does not validate the mechanism; equifinality: a homophily parameter and a recommender can both reproduce polarisation; accuracy at one level does not carry to others; LLM components cannot be mechanistically falsified; purpose alignment (the claim is causal), external grounding (real data on the mechanism or intervention), robustness (seeds, prompts, LLM, network, population size).
>
> (a) No. Reproducing polarisation is agreement at the macro level, and correct macro outcomes do not mean a correct mechanism. By equifinality, different mechanisms can produce the same end state: a simulation with a homophily parameter and one with a recommender system can both replicate polarisation equally well, so the match cannot say which mechanism explains the real platform. Validation happens at four levels (representation, individual, interactions, macro outcomes), and accuracy at one level does not guarantee accuracy at another.
>
> (b) We cannot mechanistically falsify the components of LLM agents, so equifinality could be unaddressable. In a classic ABM the mechanism is an explicit rule that can be changed or removed to test it; in an LLM agent the behaviour comes from the model's weights.
>
> (c) Purpose alignment: their claim is causal (the recommender causes polarisation), so matching the polarisation level is the wrong kind of evidence: matching an aggregate supports only "aggregate statistic reproduced", while counterfactual claims need the simulation to predict an intervention. External grounding: real-world evidence that tests the claim, such as data on what happens when the feed changes. Robustness: the conclusion should survive different seeds, temperatures, prompt wording, LLMs, networks and population sizes.

> [!exam]- (a) Explain three ways in which "a persona is not a person". (b) Why can a simulated population that matches a survey's average answers still be a poor model of the population? (c) Compare survey-based and interview-based personas, with one advantage and one disadvantage of each.
> **Key points:** flattening (Var LLM group < Var human group), essentialization (person ≈ stereotype(identity)), generative exaggeration (more context, more polarised and toxic than real people), homophily overestimation; matching means hides too little variation, wrong regression relationships, prompt sensitivity, drift over time; surveys representative, large-scale, consistent, but every answer becomes an instruction; interviews richer, only what people care about, but small, possibly unrepresentative, thematic.
>
> (a) Any three of: **Flattening**: LLM-generated members of a group can become too similar to one another, so the group's variance is smaller than a human group's. **Essentialization**: an identity ("you are a conservative") becomes too causally important; a real person is identity plus experience, personality, context and idiosyncrasy, while the LLM plays a stereotype of the identity. **Generative exaggeration**: giving agents more personal data (username, biography, recent tweets) makes them more ideologically consistent but more polarised and toxic than the real people, because they reconstruct a person from sparse information. **Homophily overestimation**: LLM-generated networks match aggregate structure but make similarity matter too much in who connects to whom.
>
> (b) A matching mean can hide that the responses have too little variation, that the relationships between answers and characteristics (regression relationships) differ from the real survey, that small prompt changes alter the distribution, and that rerunning the same prompt months later can change the results.
>
> (c) Surveys (such as ANES) are mostly representative, large-scale, consistent and heterogeneous, but a persona is still a compressed description, and since respondents answer every question, every answer, even one they hardly care about, can become a behavioural instruction. Interviews (two-hour interviews whose transcript is the agent's memory) give richer individual grounding and contain only what people care about, but they are smaller in scale, can be unrepresentative and are still thematic: you cannot ask about everything.

> [!exam]- A researcher builds a simulation to study echo chambers. All agents share one persona; each agent's prompt states "You are taking part in a study on echo chambers; you prefer to talk to like-minded people"; at each step agents receive the current share of agents holding each opinion, and their prompt is rebuilt from scratch without any record of earlier steps. Which PIMMUR principles are violated? Justify each.
> **Key points:** profile heterogeneity (one persona); unawareness (told the hypothesis); minimal control (the prompt hands every agent the behaviour under study); interaction (researcher-provided aggregates); memory (stateless); realism only if claims about real human dynamics are made without empirical reference.
>
> **Profile heterogeneity** is violated: one shared persona gives no diversity of backgrounds, so results reflect a single model distribution. **Unawareness** is violated: the agents are told the hypothesis (a study on echo chambers) and may produce what they think is expected. **Minimal control** is violated: the prompt hands every agent the very behaviour under study, so any echo chamber was put in by the researcher. (An added distinction: a preference that varies across individual personas, as in the Schelling City example, would instead be part of profile design.) **Interaction** is violated: agents react to statistical aggregates provided by the researcher instead of to the specific actions of other agents. **Memory** is violated: prompts are rebuilt statelessly, so nothing is internalised and retained across time. **Realism** would also be violated if the researcher claims the result resembles real human echo chambers without comparing to empirical data from real societies.

> [!exam]- Multiple choice (one answer). In the retrieval score of Generative Agents, which term is obtained by asking the language model to rate a memory on a scale from 1 to 10?
> **Key points:** importance is the LLM rating; recency is exponential decay over the time steps; relevance is cosine similarity of embeddings; authenticity belongs to S³.
>
> (a) Recency (b) Importance (c) Relevance (d) Authenticity
>
> **Answer: (b).** Importance runs from 1 (mundane) to 10 (poignant) and is an LLM call. Recency is an exponential decay over the time steps, relevance is the cosine similarity between query and memory embeddings, and authenticity (who the source is) is part of S³'s memory scoring.

> [!exam]- Multiple selection (select all that apply). A simulation is correctly implemented, its parameters were fitted to observed data, and its result is the same over ten random seeds and three LLMs. Which statements are correct?
> **Key points:** verification, calibration and robustness are satisfied; this does not establish validity; validation is always relative to an intended application.
>
> (a) The simulation has been verified. (b) The simulation has been calibrated. (c) The simulation is therefore a valid model of human behaviour. (d) Whether it is valid depends on the purpose it is used for.
>
> **Answer: (a), (b), (d).** Correct implementation is verification, fitting parameters to data is calibration, and stable results across seeds and models show robustness. A simulation can satisfy all of these and still be an invalid model of humans: validation asks whether it is accurate enough for a specific purpose, under specific conditions.

> [!exam]- Multiple selection (select all that apply). Which statements about S³ are correct?
> **Key points:** S³ was validated with real data and other models; its memory pool is curated and scores recency, relevance and authenticity; a full stream scored by importance is Generative Agents; human judgment alone was Social Simulacra.
>
> (a) It was validated against real data and by comparison with other models. (b) Its memory pool is curated and scores posts by recency, relevance and authenticity. (c) Its memory is a full timestamped stream scored by an LLM importance rating. (d) Its main validation was people judging whether conversations look real.
>
> **Answer: (a), (b).** (c) describes Generative Agents' memory stream, and (d) describes Social Simulacra's believability study.

> [!exam]- Multiple choice (one answer). A city wants to use a simulated society to choose between two tax policies. Which evidence would at least begin to support that use?
> **Key points:** choosing a policy is a decision-making use and needs strong validation; only predicting an intervention may support counterfactual claims; believability, averages and distributions support weaker claims.
>
> (a) Generated residents' posts look human to crowdworkers (b) The simulation matches the average income of the real city (c) The simulated population's opinions match the real distribution (d) The simulation correctly predicted the effect of an earlier real policy change
>
> **Answer: (d).** Choosing a policy sits at the decision-making end and needs strong validation. Looking believable supports only "outputs are plausible", matching an average or a distribution supports claims about the population, and only predicting an intervention may support counterfactual claims.

> [!exam]- Multiple choice (one answer). What does OASIS's algorithmic feed add to a social network simulation?
> **Key points:** the platform becomes part of the simulation; exposure: what an agent can react to depends on the recommender; not memory scoring, personas or the timeline.
>
> (a) Exposure: what an agent can react to depends on what the recommender shows it (b) Authenticity scoring of each post's source (c) A Game Master that resolves action conflicts (d) Personas built from survey answers
>
> **Answer: (a).** With a feed, the platform is part of the simulation. Authenticity scoring belongs to S³'s memory pool, the Game Master to Concordia, and survey-based personas to work such as the ANES personas.

## Flashcards

> [!card]- In Schelling's segregation model, when does an agent move?
> When the share of other-group neighbours is at least its tolerance τ.

> [!card]- In Schelling's model, what does 1 − τ measure?
> The share of same-group neighbours an agent wants.

> [!card]- What is the main finding of Schelling's segregation model?
> Wanting only about a third of neighbours alike already produces segregation.

> [!card]- What replaces the behavioural rule f in a generative agent-based model?
> An LLM policy π conditioned on a text persona.

> [!card]- How does multi-agent orchestration differ from social simulation in its aim?
> Orchestration tackles a specific task; simulation generates possible outcomes of agent behaviour.

> [!card]- What does Social Simulacra's believability study show, and what does it not show?
> The conversations are plausible; not that the community would behave like a real one.

> [!card]- What does Social Simulacra lack compared with later agentic societies?
> Memory, interaction protocols and reflection.

> [!card]- What is the generative-agent architecture of Generative Agents?
> Model + memory + retrieval + planning + reflection + environment.

> [!card]- Why is summarising the memory stream not enough in Generative Agents?
> Too much memory to summarise, and its context is too diverse.

> [!card]- What are the three terms of the Generative Agents retrieval score?
> Recency, importance, relevance.

> [!card]- How is recency computed in the Generative Agents retrieval score?
> Exponential decay over the time steps.

> [!card]- How is relevance computed in the Generative Agents retrieval score?
> Cosine similarity between the query and memory embeddings.

> [!card]- Why does the Generative Agents retrieval score include importance?
> So rare, significant events are not drowned out by routine observations.

> [!card]- Why are reflections stored back in the Generative Agents memory stream?
> So they can be retrieved and reflected upon again, forming a tree.

> [!card]- Besides exchanging information, what does dialogue do in Generative Agents?
> It is a state transition: what is said enters memory and shapes later actions.

> [!card]- Which three phenomena emerged after nudging two agents in Generative Agents?
> Information diffusion, relationship formation, coordination.

> [!card]- What is the Game Master in Concordia?
> The environment run by a generative agent, like a Dungeon Master for agents.

> [!card]- Name the four responsibilities of Concordia's Game Master.
> Keep the world state consistent, communicate observable state, decide action effects, resolve conflicts.

> [!card]- Why does Concordia's Game Master keep grounded variables?
> So exact quantities like money stay consistent, which an LLM narrator alone would not ensure.

> [!card]- What is the working memory z of a Concordia agent?
> The set of components relevant for the current action.

> [!card]- How does Concordia's agent loop differ from RL's observe-act loop?
> An agent can gather several observations before it acts.

> [!card]- In Concordia's quasi-simultaneous timeline, how is the order of actions within a time slot decided?
> It is randomised.

> [!card]- What does the modeller specify in a classic agent-based model?
> The behavioural rules.

> [!card]- What does the modeller specify in reinforcement learning?
> What counts as success: rewards or utilities.

> [!card]- What does the modeller specify in a generative agentic simulation?
> No rules, utilities or maths: the LLM's pre-training supplies behaviour.

> [!card]- How does S³ score the authenticity of a post?
> By source: a mutual follower outranks a one-way follow, which outranks a platform recommendation.

> [!card]- What new dimension does OASIS's algorithmic feed add to social simulation?
> Exposure: what an agent sees depends on the recommender.

> [!card]- Why can survey answers make poor personas?
> Every answer, even on things people barely care about, becomes a behavioural instruction.

> [!card]- What is the advantage of interview-based personas over survey-based ones?
> Richer individual grounding: people talk only about what they care about.

> [!card]- Name the five factors that determine the outcome of an agentic society simulation.
> Foundation LLM, agent design, interaction structure, environment, simulation mechanics.

> [!card]- What is flattening in LLM personas?
> Simulated group members can become too similar: less variance than real people.

> [!card]- Simulated members of a group are more alike than real members. What is this persona failure called?
> Flattening.

> [!card]- What is essentialization in LLM personas?
> An identity becomes too causally important: person ≈ stereotype(identity).

> [!card]- What is generative exaggeration?
> More personal context makes agents more polarised and toxic than the real people.

> [!card]- What do LLM-generated social networks get wrong despite realistic structure?
> They overestimate homophily: similarity matters too much in who connects.

> [!card]- What is the difference between verification and validation of a simulation?
> Verification: software implements the conceptual model. Validation: accurate enough for its purpose.

> [!card]- Why is there no such thing as a "valid simulation" on its own?
> Validity is always for a specific purpose, under specific conditions.

> [!card]- What are the four levels at which a social simulation can be validated?
> Representation, individual, interactions, macro-level outcomes.

> [!card]- What is equifinality?
> Different mechanisms producing the same aggregate outcome, so the match cannot identify the mechanism.

> [!card]- A homophily rule and a recommender both reproduce the same polarisation. What is this problem called?
> Equifinality.

> [!card]- Why may equifinality be unaddressable for LLM agents?
> Their components cannot be mechanistically falsified.

> [!card]- Name the five ways social simulations are validated today.
> Human judgment, known phenomena, other models, real data, internal consistency.

> [!card]- What evidence may support counterfactual claims about a simulated society?
> Correctly predicting the effect of an intervention.

> [!card]- What are the three parts of a minimal validation requirement?
> Purpose alignment, external grounding, robustness.

> [!card]- Which uses of an agentic society need the strongest validation?
> Decision-making uses, such as policy prediction and replacing human experiments.

> [!card]- What does the minimal control principle of PIMMUR demand?
> Only essential context and action space, so behaviour is not induced by researcher cues.

> [!card]- What does the profile heterogeneity principle of PIMMUR demand?
> Agents with diverse backgrounds, avoiding a single model's distribution.

> [!card]- What does the interaction principle of PIMMUR demand?
> Agents react to others' specific actions instead of aggregates the researcher provides.

> [!card]- What does the realism principle of PIMMUR demand?
> Claims of human-like dynamics use empirical data from real societies as reference.

> [!card]- What does the unawareness principle of PIMMUR demand?
> Agents do not know the hypothesis, design or evaluation criteria.

> [!card]- True or false: In Generative Agents, relevance is an LLM rating of each memory from 1 to 10.
> **False.** That is importance; relevance is cosine similarity of embeddings.

> [!card]- True or false: In Concordia's quasi-simultaneous timeline, the order of actions within a time slot is fixed.
> **False.** The order is randomised.

> [!card]- True or false: In Concordia, if Alice has €20 and says "I spend €50", the Game Master records the transaction as successful.
> **False.** The grounded variable shows €20, so the transaction fails.

> [!card]- True or false: S³'s memory pool scores posts by recency, relevance and importance.
> **False.** The third score is authenticity: who the source is.

> [!card]- True or false: A simulation that reproduces real polarisation levels has a validated mechanism.
> **False.** Equifinality: other mechanisms can reproduce the same outcome.

> [!card]- Multiple selection: which are PIMMUR principles? (a) Profile heterogeneity (b) Interaction (c) Maximal control (d) Memory (e) Unawareness (f) Realism
> (a), (b), (d), (e), (f). The principle is minimal control.

## Links

- **Course:** [[AGAI - Overview|Course overview]]
- **Related lectures:** [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems]] (social simulation as a reason for multi-agent systems; Reflexion), [[AGAI-L09 - Agentic Retrieval]] (retrieval), [[AGAI-L08 - Tools, Memory and Planning]] (memory, planning), [[AGAI-L06b - What Would Make a Chatbot an Agent]] (agent-based modelling)
- **Labs:** [[AGAI-Lab03 - Reasoning, Memory and Tools]] (open-loop planning in the Coin House)
- **Concepts:** [[Generative Agent-Based Modelling]], [[Generative Agents]], [[Simulation Validation]], [[Agent-Based Modelling]], [[Agent Memory]], [[Multi-Agent System]], [[LLM Agent]], [[Retrieval-Augmented Generation]], [[Dense Retrieval]], [[Reflexion]], [[ReAct]], [[Reinforcement Learning]], [[Reward Signal]], [[Recommender System]]
- **Source:** Agentic Artificial Intelligence, Lecture 12, "Agentic Societies", guest lecture by Dimitris Michailidis (prosocial dynamics lab), UvA, 3 December 2026.
- **Works cited:** "Social Simulacra: Creating Populated Prototypes for Social Computing Systems" (2022). J. S. Park et al., "Generative Agents: Interactive Simulacra of Human Behavior", UIST 2023. "Generative agent-based modeling with actions grounded in physical, social, or digital space using Concordia" (2023). "S³: Social-network Simulation System with Large Language Model-Empowered Agents" (2023). "OASIS: Open Agent Social Interaction Simulations With One Million Agents" (2024). "AgentSociety: Large-Scale Simulation of LLM-Driven Generative Agents Advances Understanding of Human Behaviors and Society" (2025). "Large Language Models as Simulated Economic Agents: What Can We Learn from Homo Silicus?" (2026). "Generative Agent Simulations of 1,000 People" (2024). "Synthetic Replacements for Human Survey Data? The Perils of Large Language Models" (2024). "Large language models that replace human participants can harmfully misportray and flatten identity groups" (2025). "Generative exaggeration in LLM social agents: Consistency, bias, and toxicity" (2026). "LLMs generate structurally realistic social networks but overestimate political homophily" (2024). "Verification and validation of simulation models" (2013). "Validation is the central challenge for generative social simulation: a critical review of LLMs in agent-based modeling" (2026). "The PIMMUR Principles: Ensuring Validity in Collective Behavior of LLM Societies" (2026). M. Grootendorst and J. Alammar, *An Illustrated Guide to AI Agents* (O'Reilly, 2026).
