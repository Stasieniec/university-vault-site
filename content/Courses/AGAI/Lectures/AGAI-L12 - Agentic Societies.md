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
> What happens when the agents of an agent-based model are LLMs? A classic agent-based model gives each agent a simple rule; a generative one replaces the rule with an LLM acting from a persona written in text. Two systems carry the topic. **Generative Agents** (Park et al., 2023) puts 25 prompted LLM agents in a sandbox town, gives each a memory stream with retrieval, reflection and top-down planning, and shows behaviour nobody scripted, such as news of a Valentine's Day party spreading from agent to agent. **OASIS** (Yang et al., 2024) simulates X and Reddit with up to a million agents and a recommender feed, and reproduces information spreading, group polarisation and the herd effect, with agents drifting to extremes and following the herd more than people do.
>
> The rest is about trust: a persona is not a person, a simulation can reproduce the right aggregate with the wrong mechanism (equifinality), and the evidence has to match the claim.
>
> The final asks three multiple-choice questions on this topic. Mock final Q23 (OASIS findings) and Q24 (Generative Agents) come from here.

## A young field with many names

**Agentic societies**, **generative agent-based modelling (GABM)** and **generative social simulation** all mean [[Generative Agent-Based Modelling|simulating a society whose members are LLM agents]]. Uses range from games and better agent design to policy-making (what would a different social media feed do to people?) and research on network phenomena such as information spreading.

## Before LLMs: simple rules, complex behaviour

An [[Agent-Based Modelling|agent-based model (ABM)]] specifies how individual agents behave and lets the system's behaviour emerge from their interactions. In **Schelling's model of segregation**, each agent on a grid moves when the share of other-group neighbours reaches its **tolerance** $\tau$. Even agents that want only about a third of their neighbours alike turn a mixed grid into single-colour regions: nobody wants a segregated city, yet it emerges. ABMs like this are **interpretable and controllable** (change $\tau$ and watch), **but simple**: real people do not choose where to live by one threshold.

## Large language models change the agent

A generative ABM keeps the loop (observation, decision, action) and swaps the decision: **from $f$ to $\pi$, from maths to text**. With $o$ the observation and $a$ the action (notation added here):

$$\text{ABM: } a = f(o; \tau) \qquad\longrightarrow\qquad \text{generative ABM: } a \sim \pi_{\text{LLM}}(\cdot \mid \text{persona}, o)$$

The agent's character is a **persona**, a text description of who it is, given to the LLM as its prompt: "You are a resident of Schelling City. You like to be surrounded by like-minded people, but you also like to listen to other opinions." No threshold appears: the LLM turns the persona into behaviour from what it learned in human text.

Both this and the systems of [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems|Lecture 10]] are [[Multi-Agent System|multi-agent systems]], with different aims. **Multi-agent orchestration** coordinates agents **to tackle a specific task**. **Social simulation** gives agents roles that interact through a shared **environment**, **to generate different possible outcomes**.

## Social Simulacra (2022): one model writes a community

**Social Simulacra** prototypes online communities: **a single model (GPT-3) generates the whole simulation**, from a few seed personas to many more personas, posts and replies. People mistook its conversations for real Reddit ones more often than human-written ones, which shows the output is **plausible** and nothing more. It has the building blocks of agentic societies (**persona creation and conditioning**, **heterogeneous populations**, **social interaction via text generation**) but lacks **memory, interaction protocols and reflection**: each generation is one shot.

## Generative Agents (2023): interactive simulacra

[[Generative Agents]] (Park et al., 2023) puts **25 agents** in **Smallville**, a small sandbox town inspired by the game The Sims, with houses, a cafe, a bar, a park, a school, a dorm and stores. The agents **sleep, work, talk, remember, make plans, form relationships and transmit information**. The goal is **believable behaviour**: agents that act as a person plausibly would.

Everything is **natural language**. Each agent starts from a one-paragraph description of its identity (job, relationships), stored as its first memories. Agents write their plans and actions as sentences ("Isabella is setting up the cafe"), the town is described to them in text (a tree of areas and objects turned into sentences), and a user can talk to an agent in plain language. **Nothing is trained**: the agents are an existing chat model (gpt-3.5-turbo) prompted through the architecture below. There is **no reinforcement learning, no reward and no fine-tuning**; all behaviour comes from prompting plus memory.

> [!definition] Generative agent (the architecture of Park et al., as summarised in the course)
> $$\text{agent} = \text{model} + \text{memory} + \text{retrieval} + \text{planning} + \text{reflection} + \text{environment}$$

```mermaid
flowchart LR
  PE[Perceive] --> MS[(Memory stream)]
  MS --> RT[Retrieve] --> RM[Retrieved memories] --> AC[Act]
  RM --> PL[Plan] --> MS
  RM --> RF[Reflect] --> MS
```

### Memory: a stream with retrieval on top

The **memory stream** is a timestamped log, in natural language, of everything the agent observes ("22:48:20: desk is idle"); its plans, reflections and conversations go in too. Summarising it into the prompt, a short-term memory strategy from [[AGAI-L08 - Tools, Memory and Planning|Lecture 8]] ([[Agent Memory]]), does not work: **there is too much memory to summarise**, and it is **diverse** (relationships, observations, actions, plans). So the agent puts **information retrieval on top of the memory stream**, as in [[Retrieval-Augmented Generation|retrieval-augmented generation]] ([[AGAI-L09 - Agentic Retrieval|Lecture 9]]). Each memory $m$ is scored for the current query $q$, and the top memories go into the prompt.

> [!formula] Retrieval score in Generative Agents
> $$\text{score}(m \mid q) = \text{recency}(m) + \text{importance}(m) + \text{relevance}(m, q)$$

where:
- $\text{recency}(m)$: **exponential decay over the time steps**, so recent memories score high;
- $\text{importance}(m)$: an **LLM call rates the memory from 1 (mundane) to 10 (poignant)**;
- $\text{relevance}(m, q)$: the **cosine similarity** of the query's and the memory's embeddings (vectors representing meaning, see [[Dense Retrieval]]).

Asked "What are you looking forward to the most right now?", the agent Isabella retrieves "Isabella is planning a Valentine's Day party at Hobbs Cafe": it has the highest total score, so it enters the prompt and she answers that she looks forward to the party.

(An added explanation: each term covers a gap in the others. Relevance alone could surface an old memory that happens to match, recency alone would fill the prompt with "desk is idle", and importance keeps rare, significant events retrievable.)

### Reflection: higher-level memories

Klaus Mueller, one of the agents, stores many observations, but how should they affect his behaviour? **Reflection** builds **higher-level memories**:

```pseudo
Algorithm: Reflection (Generative Agents)
─────────────────────────────────────────
1. Retrieve the 100 most recent memories
2. LLM: generate 3 questions about their subjects
   e.g. "What topic is Klaus Mueller passionate about?"
3. For each question: embed it, retrieve relevant memories
4. LLM: generate high-level insights from them
   e.g. "Klaus Mueller is dedicated to research"
5. Store the reflections in the memory stream
```

Because reflections go back into the stream, they can be retrieved and **reflected upon** again, building a tree of ever more abstract memories above the raw observations. (Added here: unlike [[Reflexion]], there is no failure signal; reflection condenses observations into general statements.)

### Planning, reacting and dialogue

Without a plan, Klaus could do research all day and never prepare for a party at 19:00. **Planning creates a future sequence of actions, top-down**: an LLM call writes a **rough sketch of the day** in broad strokes ("Eddy will work on his music composition from 13:00 to 17:00"), and further calls **recursively decompose** it into shorter actions ("13:00: start by brainstorming some ideas", "16:00: take a quick break"). Plans are stored in the memory stream, so they are retrieved like any memory.

Plans are **constantly adapted to observations**, much like [[ReAct]]. Each step the agent perceives, retrieves relevant memories and decides whether to **react**: if not, it continues the plan; if so, it **replans**. Then it acts, possibly by starting a dialogue (John sees his son Eddy taking a walk, recalls Eddy's music project and asks about it).

Dialogue is **information exchange, but also a state transition**: everything said is saved into the memory stream and can be acted on later. Dialogue **emerges through reactions**; nobody scripts it.

### Nudging and emergence

The authors seeded a few intentions and let the town run. **Isabella was given one: she wants to throw a Valentine's Day party** at Hobbs Cafe (another agent, Maria, was given a crush on Klaus). Over two simulated days she invited friends and customers, **the news spread from agent to agent in conversation**, agents asked each other on dates to the party, helped decorate, and several invited agents **showed up together at the right place and time**. None of this was scripted: models trained on human text find such interaction natural and choose to do it. Likewise, word that Sam was running for mayor spread through the town.

Three emergent social behaviours: **information diffusion** (the party, the candidacy), **relationship formation** (agents remember whom they met; the **network density**, the share of pairs of agents who know each other, rose sharply) and **coordination** (agents arranging to meet at the party).

### Did it work? Interviews and ablations

To test believability, the authors **interviewed** the agents in natural language about themselves, their memories, plans, reactions and reflections, and human evaluators ranked how believable the answers were. They compared the full architecture with **ablations** that removed parts of it: no reflection; no reflection and no planning; and no observation (memory), reflection or planning. They also had human crowdworkers write answers in the agents' role.

- **The full architecture was the most believable**, ahead of the crowdworkers' answers too.
- **Removing reflection made agents less believable; also removing planning made them less believable still, and removing observation as well was worst.** Observation, planning and reflection each contribute to believability.
- Typical errors: **failing to retrieve** a memory, **embellishing** with invented details, and agents that were **overly formal and overly cooperative**, which the authors put down to the model's instruction tuning.

## Concordia (2023): the Game Master

In Generative Agents the world is game code with hard-coded rules, which does not generalise beyond a toy town. **Concordia** makes the environment partly generative: the **Game Master (GM)**, like the Dungeon Master of a tabletop role-playing game, **becomes an agent instead of software**.

> [!definition] The Game Master (Concordia)
> The GM **maintains a consistent state of the world**, **communicates the observable state to the agents**, **decides the effects of agents' actions on the state of the world**, and **resolves action conflicts**.

Agents send **action attempts**; the GM decides which events actually happen and sends each agent its observation.

### Memory as a set of components

A Concordia agent acts from a **working memory** of **components**: predefined objects whose types the modeller decides (possessions, mood, identity, hunger), each a natural-language statement an LLM summarises from the agent's full memory. **Unlike RL** ([[Reinforcement Learning|reinforcement learning]]), an agent can gather several observations before acting.

### The GM is a generative agent

The GM has its own memory and components, and keeps **grounded variables**: exact quantities (money, possessions) it checks.

> [!example] Alice has €20
> **Alice:** "I spend €50." GM checks: money = €20. **Event:** "Transaction fails."
> **Alice:** "I spend €10." **Event:** "Transaction succeeds." **Grounded variable:** Alice's money = €10.

Without the check, an LLM narrating the world could let Alice spend money she does not have. The GM resolves time **sequentially** (one agent at a time) or **quasi-simultaneously** (everyone acts in a time slot, resolved in **randomised order**, then the clock moves on).

## A paradigm shift

What the modeller specifies changes. **ABMs:** the **behavioural rules**. **Reinforcement learning:** **what counts as a success** (rewards, utilities; [[Reward Signal]]). **Generative agentic simulations:** the LLM is pre-trained on massive text, so **no utilities, rules or mathematical expressions are needed**. That is **extraordinarily powerful, yet also very dangerous**.

## Social networks: S³ and OASIS

Social networks are mostly text, so adding LLMs is easy, and there is plenty of real data to compare to. The aim: simulate polarisation, echo chambers and information diffusion, and test **interventions**.

### S³: the Social-network Simulation System

Each **S³** agent starts from a real user, with a persona, an **emotion** and an **attitude** that an LLM updates from what it sees, and a place in the real follow **graph**. Its **memory pool** is curated instead of a full stream, scoring posts by recency, relevance and **authenticity** (who the source is). It was evaluated against **real data**: each user's next emotion, attitude and repost, and the network's real evolution.

### OASIS: a million agents and a feed

**OASIS** (Yang et al., 2024) asks whether simulation results hold up at large scale. It simulates two real platforms, **X and Reddit**, with **up to 1 million LLM agents**. Its key move: **the platform becomes part of the simulation**. Agents no longer just sit in a social graph; a **recommender system** builds each agent's **feed**, which adds a new dimension, **exposure**: what an agent can react to depends on what the [[Recommender System|recommender]] shows it.

Its parts:

- **Environment server:** the shared platform state (users, posts, comments, follows, the record of actions).
- **Recommender system:** picks a small ranked feed per agent. On X it mixes posts from followed accounts, ranked by popularity, with other posts matched to the agent's interests; on Reddit it uses Reddit's own "hot" ranking.
- **Agent module:** each agent's profile, its memory of posts seen and its own past actions, and a fixed set of social media actions (post, comment, repost, like, dislike, follow, mute, search, do nothing).
- **Time engine:** not everyone is online at once, so agents are **activated with a probability** from their activity profile.
- **Scalable inference:** many LLM calls in parallel on GPUs.

As in Generative Agents, the agents are prompted LLMs; nothing is trained.

**What OASIS found:**

- **Information spreading:** replaying real Twitter cascades, simulated spreading matched the real ones in scale and breadth, but spread less deep.
- **Group polarisation:** agents discussing a dilemma, starting from cautious views, **became more extreme over time** (ever more cautious): LLM agents drift toward extremism through interaction. The effect was **stronger with an uncensored model** (one with its safety guardrails removed) than with an aligned one.
- **Herd effect** (piling onto what others already approved or rejected): compared with a classic experiment on humans, **agents were more susceptible to the herd effect than people**. After a comment got an early dislike, agents kept disliking it, while humans were more critical and more often pushed it back up.
- **Misinformation against official news:** pairs of real news items and fake look-alikes were posted; **misinformation drew more posts than the official news**, for every topic.
- **Scale:** the same core agents placed in larger networks showed **stronger group dynamics** (a clear herd effect only appeared with many agents) and gave **more diverse and more helpful opinions**. Whether **more scale means more truth** stays open.

## From human to agent: where personas come from

**Surveys** (such as the American National Election Studies) turn each respondent's demographics and attitudes into a persona. They are **representative (mostly), large-scale, consistent and heterogeneous**, but since respondents answer every question, **every answer can become a behavioural instruction**. **Interviews**: the transcript of a two-hour interview **serves as the agent's memory**, giving **richer individual grounding**, because people talk about what they care about; but they are **smaller in scale, can be unrepresentative, and are still thematic**.

## What determines the outcome

The **foundation LLM**, the **agent design** (persona, memory, planning), the **interaction structure** (social graph, who meets whom), the **environment** (world rules or Game Master, platform) and the **simulation mechanics** (time, activation, scale, randomness).

## A persona is not a person

**Conditioning an LLM on demographics does not guarantee human-like variety.**

- **Flattening:** simulated members of a group are too similar to one another: $\text{Var}(\text{LLM group}) < \text{Var}(\text{human group})$.
- **Essentialization:** an identity becomes too causally important ("You are a conservative" drives everything): person ≈ stereotype(identity).
- **Matching means hides properties:** a simulated population can match a survey's averages while its answers vary too little, relate to age or income differently (**regression relationships**), shift with small prompt changes, and change when rerun months later.
- **Generative exaggeration:** more personal context (username, biography, recent tweets) makes agents more consistent but **more polarised and more toxic than the real people**.
- **Homophily overestimation:** LLM-generated social networks look realistic on aggregate structure but **overestimate homophily** (the tendency to connect with similar others). **Matching metrics is not enough.**

## Evaluation, verification, validation

> [!definition] Evaluation, verification, calibration, robustness, validation
> - **Evaluation** (the umbrella term): a well-defined set of tests or metrics to determine whether the system adheres to specific criteria.
> - **Verification:** ensuring that the computerised model (the software) correctly implements our conceptual model and works without errors.
> - **Calibration:** choosing the parameters that best fit observed data.
> - **Robustness:** does the result survive different runs, models, prompts, settings?
> - **Validation:** ensuring that the model has sufficient accuracy **for its intended application**.

**A simulation can be correctly implemented, satisfy all of the first four, and still be an invalid model of humans.** There is no "valid simulation", only a **valid simulation for a specific purpose, under specific conditions** ([[Simulation Validation]]).

### What are we validating?

A simulation can be right or wrong at four levels: **representation** (personas), **individual** (decisions), **interactions** (connections, information flow) and **macro-level outcomes** (polarisation, information spreading). **Accuracy at one level does not guarantee accuracy at another.**

And **correct macro outcomes do not mean a correct mechanism**. This is **equifinality**: different mechanisms reaching the same end state. A simulation with a **homophily parameter** and one with a **recommender system** can replicate polarisation equally well, so the match cannot say which mechanism explains the real world. For LLM agents equifinality could be **unaddressable**, because we **cannot mechanistically falsify their components** (added explanation: a classic ABM's rule can be changed or removed to test it; an LLM's behaviour sits in its weights).

### How validation is done today

Five approaches: **human judgment** (does it look real?), **known phenomena** (does polarisation emerge?), **other models**, **real data**, and **internal consistency** (sensitivity analysis, multiple seeds).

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

- **Purpose alignment:** what exactly are we claiming? For "this model captures political polarisation", "posts look human" is bad validation; "polarisation dynamics match empirical data" is better.
- **External grounding:** what real-world evidence tests the claim?
- **Robustness:** does the conclusion survive reasonable changes (seed, temperature, prompt wording, LLM, network, population size)?

## PIMMUR: making sure phenomena emerge

A simulated society is interesting only if its collective behaviour **emerges** from the agents instead of being **hard-coded** by the researcher. The **PIMMUR principles**:

1. **Profile heterogeneity:** agents with diverse backgrounds, avoiding the artifacts of one model's distribution.
2. **Interaction:** agents react to the specific actions of others, or to an environment others shaped, instead of to statistical aggregates the researcher provides.
3. **Memory:** agents keep and update internal states across time.
4. **Minimal control:** only the essential context and action space, so behaviour is not induced by cues of what is expected.
5. **Unawareness:** agents do not know the hypothesis, design or evaluation criteria. An agent told "this is a study of echo chambers" may produce one.
6. **Realism:** claims that behaviour resembles real human dynamics need empirical data from real societies as the reference.

## Useful, but for what?

The validation a simulation needs depends on its use: **exploration** (world building, hypothesis generation, design prototyping) needs less, **decision-making** (policy prediction, replacing human experiments) needs strong validation. Agentic societies can generate believable societies and reproduce some human behaviour, but cannot (yet) predict real societies and interventions.

## What to be able to answer

- Generative Agents: Smallville, natural language throughout, no training; the memory stream and its three retrieval terms; reflection; top-down recursive planning and reacting; the unscripted Valentine's Day party; the interviews and ablations.
- OASIS: X and Reddit, up to a million agents, the recommender and exposure, the time engine; its findings on spreading, polarisation (uncensored models), herd effect (agents more than people), misinformation and scale.
- Generative against classic ABM; orchestration against simulation; what Social Simulacra, Concordia's Game Master and S³ add.
- Persona failure modes; verification against validation; equifinality; which evidence supports which claim; PIMMUR.

The exam questions below give the model answers.

## Exam questions

> [!exam]- Mock final Q23: Which findings does OASIS (Yang et al., 2024) report?
> **Key points:** group polarization, stronger with uncensored models; agents more herd-prone than people; larger groups: stronger dynamics, more diverse opinions.
>
> Options: (a) Group polarization: the agents' opinions became more extreme through interaction, more so with uncensored models. (b) The agents were more susceptible to the herd effect than people. (c) The results with 100 agents and with 100,000 agents were the same. (d) Larger groups of agents led to stronger group dynamics and more diverse opinions. (e) Posts with misinformation never spread more than posts with official news.
>
> **Answer: (a), (b), (d).**
> - (a) Correct: opinions drifted to the extreme over time, most strongly with the uncensored model.
> - (b) Correct: after an early dislike, agents piled on, while people were more critical.
> - (c) False: scale changed the results; a clear herd effect only appeared with many agents.
> - (d) Correct: the same agents in larger networks gave more diverse and more helpful opinions.
> - (e) False: OASIS found the opposite, misinformation drew more posts than the official news.

> [!exam]- Mock final Q24: Which statements about Generative Agents (Park et al., 2023) are correct?
> **Key points:** Valentine's Day party news spread unscripted; 25 agents in Smallville acting in natural language; top-down recursive planning; no RL; ablations made agents less believable.
>
> Options: (a) The agents were trained with reinforcement learning to maximise a social reward. (b) News of a Valentine's Day party spread from agent to agent without being scripted. (c) Twenty-five agents live in a sandbox town, Smallville, and describe their plans and actions in natural language. (d) Agents plan top-down: a plan for the day is recursively broken down into shorter actions. (e) Removing reflection and planning made the agents more believable.
>
> **Answer: (b), (c), (d).**
> - (a) False: nothing is trained; a chat model is prompted through memory, retrieval, reflection and planning.
> - (b) Correct: the party was seeded only as Isabella's intention; invitations, dates and attendance emerged.
> - (c) Correct: 25 agents in Smallville; plans, actions and memories are all sentences.
> - (d) Correct: a rough day plan, recursively decomposed into shorter actions, adapted when the agent reacts.
> - (e) False: the ablations made agents less believable; the full architecture was the most believable.

> [!exam]- Multiple selection: Which statements about memory retrieval in Generative Agents are correct?
> **Key points:** score = recency + importance + relevance; importance is an LLM rating; relevance is embedding similarity; no summary of the whole stream.
>
> Options: (a) Recency decays exponentially over the time steps. (b) Importance is a rating from 1 to 10 given by an LLM call. (c) Relevance is the cosine similarity between the embeddings of the query and the memory. (d) Before each decision, the whole memory stream is summarised into the prompt. (e) Importance is learned from a reward the agent receives for social success.
>
> **Answer: (a), (b), (c).**
> - (a), (b), (c) Correct: the three terms of the retrieval score, added up.
> - (d) False: there is too much and too diverse memory to summarise, so the top-scoring memories are retrieved.
> - (e) False: there is no reward or training; an LLM rates each memory from mundane to poignant.

> [!exam]- Multiple selection: Which statements about reflection and planning in Generative Agents are correct?
> **Key points:** reflections stored back in the stream, can be reflected upon; triggered by recent memories, no failure signal; plans adapted on reaction; plans stored in memory.
>
> Options: (a) Reflections are stored in the memory stream, so they can be retrieved and reflected upon again. (b) Reflection starts from the most recent memories and asks the LLM questions about them. (c) Like Reflexion, reflection is triggered when a task fails. (d) Once the day plan is written, the agent follows it without change. (e) At each step the agent decides whether to react to what it observes, and replans if it does.
>
> **Answer: (a), (b), (e).**
> - (a) Correct: this builds a tree of increasingly abstract memories.
> - (b) Correct: 100 recent memories, three questions, retrieval per question, insights.
> - (c) False: there is no failure signal; reflection condenses observations into general statements.
> - (d) False: plans are constantly adapted to observations.
> - (e) Correct: if it does not react, it continues the plan.

> [!exam]- Multiple selection: Which statements about how OASIS simulates a social network are correct?
> **Key points:** X and Reddit; recommender feed adds exposure; agents activated probabilistically; prompted LLMs, no training.
>
> Options: (a) A recommender system decides which posts each agent sees, so exposure becomes part of the simulation. (b) It simulates the platforms X and Reddit. (c) Every agent acts at every time step. (d) The agents are fine-tuned on the posts of real users. (e) It scales to about a million agents.
>
> **Answer: (a), (b), (e).**
> - (a) Correct: what an agent can react to depends on its feed.
> - (b) Correct: with X's and Reddit's own ways of ranking posts.
> - (c) False: a time engine activates agents with a probability from their activity profile.
> - (d) False: the agents are prompted LLMs; nothing is trained.
> - (e) Correct: up to 1 million agents, to test whether results hold at scale.

> [!exam]- Multiple selection: Which are responsibilities of Concordia's Game Master?
> **Key points:** consistent world state, observable state, effects of actions, conflicts; not choosing agents' actions.
>
> Options: (a) Maintain a consistent state of the world. (b) Communicate the observable state to the agents. (c) Choose each agent's next action. (d) Decide the effects of agents' actions on the world. (e) Resolve conflicts between actions.
>
> **Answer: (a), (b), (d), (e).**
> - (c) False: agents send action attempts themselves; the GM decides what they lead to, checking grounded variables such as money.

> [!exam]- Multiple selection: A simulation is correctly implemented, its parameters were fitted to observed data, and its result is the same over ten random seeds and three LLMs. Which statements are correct?
> **Key points:** verified, calibrated, robust; still not shown valid; validity is relative to a purpose.
>
> Options: (a) The simulation has been verified. (b) The simulation has been calibrated. (c) The simulation is therefore a valid model of human behaviour. (d) Whether it is valid depends on the purpose it is used for.
>
> **Answer: (a), (b), (d).**
> - (a), (b) Correct: correct implementation is verification, fitting parameters to data is calibration (and stable results show robustness).
> - (c) False: a simulation can satisfy all of these and still be an invalid model of humans.
> - (d) Correct: validation asks whether it is accurate enough for a specific purpose, under specific conditions.

> [!exam]- Multiple selection: A researcher studies echo chambers. All agents share one persona, each is told "you are taking part in a study on echo chambers", and each step agents receive the share of the population holding each opinion. Which PIMMUR principles are violated?
> **Key points:** profile heterogeneity (one persona); unawareness (told the hypothesis); interaction (researcher aggregates); memory not affected by this design.
>
> Options: (a) Profile heterogeneity. (b) Unawareness. (c) Interaction. (d) Memory.
>
> **Answer: (a), (b), (c).**
> - (a) Correct: one shared persona gives no diversity of backgrounds.
> - (b) Correct: agents told the hypothesis may produce what they think is expected.
> - (c) Correct: they react to aggregates the researcher provides instead of to each other's actions.
> - (d) False: nothing in the design says agents lose their state between steps.

## Flashcards

> [!card]- What replaces the behavioural rule f in a generative agent-based model?
> An LLM policy π conditioned on a text persona.

> [!card]- How does multi-agent orchestration differ from social simulation in its aim?
> Orchestration tackles a specific task; simulation generates possible outcomes.

> [!card]- How does Social Simulacra differ from later agentic societies?
> It lacks memory, interaction protocols and reflection; one model writes everything.

> [!card]- How many agents live in Generative Agents' town, and what is it called?
> 25 agents, in Smallville, a sandbox town inspired by The Sims.

> [!card]- What is the goal of Generative Agents?
> Believable human behaviour.

> [!card]- In what form do generative agents express their plans, actions and memories?
> Natural language sentences.

> [!card]- What is the generative-agent architecture of Generative Agents?
> Model + memory + retrieval + planning + reflection + environment.

> [!card]- What is the memory stream in Generative Agents?
> A timestamped natural-language log of everything the agent observes, plans and reflects.

> [!card]- Why is summarising the memory stream not enough in Generative Agents?
> Too much memory to summarise, and it is too diverse.

> [!card]- What are the three terms of the Generative Agents retrieval score?
> Recency, importance and relevance, added up.

> [!card]- How is importance computed in Generative Agents?
> An LLM rates each memory from 1 (mundane) to 10 (poignant).

> [!card]- How is relevance computed in Generative Agents?
> Cosine similarity of the query's and the memory's embeddings.

> [!card]- Why are reflections stored back in the Generative Agents memory stream?
> So they can be retrieved and reflected upon again, forming a tree.

> [!card]- How does reflection in Generative Agents differ from Reflexion?
> No failure signal: it condenses observations into general insights.

> [!card]- How do generative agents plan their day?
> Top-down: a rough day plan, recursively decomposed into shorter actions.

> [!card]- What does a generative agent do when it observes something unexpected?
> Decides whether to react; if so, it replans.

> [!card]- How did the Valentine's Day party start in Generative Agents?
> Isabella was seeded with the intention to throw it; nothing else was scripted.

> [!card]- What emerged from Isabella's party plan in Generative Agents?
> Invitations spread, agents asked each other on dates, several showed up on time.

> [!card]- Name the three emergent social behaviours shown by Generative Agents.
> Information diffusion, relationship formation, coordination.

> [!card]- How was believability of Generative Agents evaluated?
> Agents were interviewed; human evaluators ranked the answers against ablations and crowdworkers.

> [!card]- What did the Generative Agents ablations show?
> Removing reflection, planning or observation made agents less believable; the full architecture was best.

> [!card]- What is the Game Master in Concordia?
> The environment run by a generative agent, like a Dungeon Master for agents.

> [!card]- Why does Concordia's Game Master keep grounded variables?
> So exact quantities like money stay consistent; an LLM narrator alone would not ensure it.

> [!card]- What does the modeller specify in a generative agentic simulation?
> No rules, utilities or maths: the LLM's pre-training supplies behaviour.

> [!card]- Which two platforms does OASIS simulate?
> X and Reddit.

> [!card]- Why does OASIS's recommender feed add exposure to social simulation?
> What an agent can react to depends on what its feed shows it.

> [!card]- How does OASIS decide which agents act at a time step?
> A time engine activates agents with a probability from their activity profile.

> [!card]- What did OASIS find on group polarisation?
> Agents' opinions became more extreme through interaction, more so with uncensored models.

> [!card]- How did OASIS agents compare with humans on the herd effect?
> Agents were more susceptible; humans were more critical.

> [!card]- In OASIS, which spread more: misinformation or official news?
> Misinformation drew more posts than the official news.

> [!card]- What changed in OASIS when the same agents were placed in larger networks?
> Stronger group dynamics, more diverse and more helpful opinions.

> [!card]- What is flattening in LLM personas?
> Simulated group members are too similar: less variance than real people.

> [!card]- What is essentialization in LLM personas?
> An identity becomes too causally important: person ≈ stereotype(identity).

> [!card]- What is generative exaggeration?
> More personal context makes agents more polarised and toxic than the real people.

> [!card]- What is the difference between verification and validation of a simulation?
> Verification: software implements the conceptual model. Validation: accurate enough for its purpose.

> [!card]- What is equifinality?
> Different mechanisms producing the same aggregate outcome.

> [!card]- A homophily rule and a recommender both reproduce the same polarisation. What is this problem called?
> Equifinality.

> [!card]- Why may equifinality be unaddressable for LLM agents?
> Their components cannot be mechanistically falsified.

> [!card]- What evidence may support counterfactual claims about a simulated society?
> Correctly predicting the effect of an intervention.

> [!card]- What are the three parts of a minimal validation requirement?
> Purpose alignment, external grounding, robustness.

> [!card]- What does the unawareness principle of PIMMUR demand?
> Agents do not know the hypothesis, design or evaluation criteria.

> [!card]- Agents react to population shares the researcher provides. Which PIMMUR principle does this break?
> Interaction: agents should react to specific actions of others.

> [!card]- True or false: Generative Agents were trained with reinforcement learning to be believable.
> **False.** They are a prompted chat model; nothing is trained.

> [!card]- True or false: In Generative Agents, relevance is an LLM rating of each memory from 1 to 10.
> **False.** That is importance; relevance is cosine similarity of embeddings.

> [!card]- True or false: OASIS found humans more susceptible to the herd effect than agents.
> **False.** Agents were more susceptible; humans were more critical.

> [!card]- True or false: In OASIS, group polarisation was stronger with uncensored models.
> **True.** Removing safety guardrails made the drift to extremes stronger.

> [!card]- Multiple selection: which are findings of OASIS? (a) group polarisation (b) agents more herd-prone than people (c) identical results at every scale (d) more diverse opinions in larger groups
> (a), (b), (d). Scale changed the results.

> [!card]- Multiple selection: which belong to Generative Agents? (a) memory stream (b) reflection (c) a social reward (d) top-down planning (e) a Game Master
> (a), (b), (d). No reward; the Game Master is Concordia's.

> [!card]- Multiple selection: which are PIMMUR principles? (a) Profile heterogeneity (b) Interaction (c) Maximal control (d) Memory (e) Unawareness (f) Realism
> (a), (b), (d), (e), (f). The principle is minimal control.

## Links

- **Course:** [[AGAI - Overview|Course overview]]
- **Related lectures:** [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems]] (social simulation as a reason for multi-agent systems; Reflexion), [[AGAI-L09 - Agentic Retrieval]] (retrieval), [[AGAI-L08 - Tools, Memory and Planning]] (memory, planning), [[AGAI-L06b - What Would Make a Chatbot an Agent]] (agent-based modelling)
- **Concepts:** [[Generative Agent-Based Modelling]], [[Generative Agents]], [[Simulation Validation]], [[Agent-Based Modelling]], [[Agent Memory]], [[Multi-Agent System]], [[LLM Agent]], [[Retrieval-Augmented Generation]], [[Dense Retrieval]], [[Reflexion]], [[ReAct]], [[Reinforcement Learning]], [[Reward Signal]], [[Recommender System]]
- **Source:** Agentic Artificial Intelligence, Lecture 12, "Agentic Societies", guest lecture by Dimitris Michailidis (prosocial dynamics lab), UvA, 3 December 2026.
- **Works cited:** "Social Simulacra: Creating Populated Prototypes for Social Computing Systems" (2022). J. S. Park et al., "Generative Agents: Interactive Simulacra of Human Behavior", UIST 2023. "Generative agent-based modeling with actions grounded in physical, social, or digital space using Concordia" (2023). "S³: Social-network Simulation System with Large Language Model-Empowered Agents" (2023). "OASIS: Open Agent Social Interaction Simulations With One Million Agents" (2024). "AgentSociety: Large-Scale Simulation of LLM-Driven Generative Agents Advances Understanding of Human Behaviors and Society" (2025). "Large Language Models as Simulated Economic Agents: What Can We Learn from Homo Silicus?" (2026). "Generative Agent Simulations of 1,000 People" (2024). "Synthetic Replacements for Human Survey Data? The Perils of Large Language Models" (2024). "Large language models that replace human participants can harmfully misportray and flatten identity groups" (2025). "Generative exaggeration in LLM social agents: Consistency, bias, and toxicity" (2026). "LLMs generate structurally realistic social networks but overestimate political homophily" (2024). "Verification and validation of simulation models" (2013). "Validation is the central challenge for generative social simulation: a critical review of LLMs in agent-based modeling" (2026). "The PIMMUR Principles: Ensuring Validity in Collective Behavior of LLM Societies" (2026). M. Grootendorst and J. Alammar, *An Illustrated Guide to AI Agents* (O'Reilly, 2026).
