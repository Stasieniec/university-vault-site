---
type: book-chapter
course: 5204EPRM6Y
# Chosen as the chapter matching EPRM-L05; not confirmed as an assigned week 5 reading (Canvas readings page not checked).
book: "Machine Learning in Production: From Models to Products"
chapter: 19
sections: ["A Brief History of Testing in Production", "Measuring System Success in Production", "Measuring Model Quality in Production", "Designing and Implementing Quality Measures with Telemetry", "Experimenting in Production", "A/B Experiments", "Canary Releases", "Other Experiments in Production", "Experimenting Responsibly"]
topics:
  - "[[ML Monitoring]]"
  - "[[Data Drift]]"
  - "[[CI-CD]]"
  - "[[Online and Offline Evaluation]]"
status: complete
---

# EPRM-Book Ch19: Testing and Experimenting in Production

> [!abstract] In short
> Offline tests can never cover every input or condition a real system meets, so most ML systems are also tested **in production** (online testing). Production data is the ultimate unseen, representative test set, which avoids the pitfalls of offline evaluation, but mistakes reach real users and it needs well-designed **telemetry**. System success (sales, active users) is easy to measure; **model quality** is hard, because you need to know what the right prediction was, and Christian Kästner lists the usual ways to find out: wait and see, label samples, ask users, let them complain, record their corrections, watch their reactions, run the model in the shadow. On top of telemetry you can **experiment**: **A/B tests** compare variants on randomly split users with proper statistics, **canary releases** roll a release out gradually and roll it back if telemetry says it is worse, and shadow releases, blue/green deployments and chaos engineering complete the toolkit. Experiment responsibly: small blast radius, fast rollback, and remember the users are real people.
>
> Chosen as the chapter matching [[EPRM-L05 - Telemetry and CI-CD]], which covers the monitoring toolbox and names model performance and A/B results as business monitoring; not confirmed as an assigned week 5 reading.

The chapter's running example: a video-conferencing company (not the market leader) adds **automatic meeting minutes**. On top of existing transcription, a large language model identifies topics, decisions and action items. Parity with competitors needs only a summary, but the team plans more: matching parts of the meeting to agenda items, recording who argued for and against what, scheduling follow-up meetings and filing action items in a ticket system.

## Testing in production has a long history

Offline testing (unit tests, simulated environments, testers in a lab) matters, but (as the computer scientist Edsger Dijkstra put it) testing shows the presence of bugs, never their absence, and no test environment covers everything users do. Production testing grew in steps:

- **Alpha and beta tests:** users knowingly try a pre-release version, early (alpha) or near release (beta). Today waitlists (DALL-E, ChatGPT) do the same job and double as marketing.
- **Crash reports and client-side telemetry:** software uploads stack traces and configuration when it crashes, then usage data of all kinds (features used, time on screens). Desktop apps usually let users opt out.
- **Server logs:** web applications see user behaviour on the server, usually covered only by a privacy policy. Monitoring grew from CPU and memory to application-level numbers such as concurrent users.
- **Experiments in production:** show a changed variant to some users and compare behaviour (A/B tests), or roll out releases incrementally to catch problems (canary releases). Large companies run hundreds of experiments in parallel.
- **Chaos engineering:** deliberately injecting faults in production (see below).

## Measuring system success

Most organisational goals are measured in money: licences sold, commissions, ad revenue, and trends in them as leading indicators. Less direct measures follow how users interact: active users, number of calls, returning users, engagement, satisfaction survey scores. These are **key performance indicators** in management terms, and none can be evaluated well offline. Most are easy to collect from sales records, databases, logs and surveys.

It is far easier to measure the success of the whole system than to attribute it to one component. None of the measures above says whether meeting summaries are useful. You can design **feature-level** measures: how many users enable summaries, how many keep reading them after the first try, how they rate them in surveys.

Measures differ in **latency** (how long a measure takes to react). Better summaries may show up in subscriptions only after weeks or months, while time spent reading summaries reacts within minutes. With enough users, even small changes in fast measures are visible.

## Measuring model quality in production

For ML, production has one big advantage: **production data is the ultimate unseen test data**. It is representative by definition, it did not exist at training time, so leakage and bad splits cannot affect it, and under [[Data Drift]] it always reflects the current distribution.

The hard question is **what the right prediction would have been**. Determining correctness is much harder than measuring system success and usually takes creativity. The common patterns:

- **Wait and see:** when predicting the future (weather, a game's winner, ticket prices), wait and record what happened. Results come late, and a prediction can influence its own outcome: predicting rising ticket prices makes people buy, which raises prices.
- **Crowd-source labels:** if training data was labelled by crowd workers or experts, label a random sample of production data the same way. Works wherever labelling worked before, but costs money continuously and may raise privacy concerns.
- **Prompt users:** ask whether a prediction was right ("were these action items correct?"), for a tiny fraction of predictions, or ask about satisfaction in general.
- **Allow users to complain:** a lightweight "inaccurate", "too long", "not useful" button. Less intrusive, but you only see a rate of reported problems, never positive feedback. Still enough to track quality over time or compare two models.
- **Record corrections:** users who edit the summary before sharing it show where the model was wrong and what the right answer was. Noisy: unedited output is not necessarily correct, and some edits add information unrelated to model errors.
- **Observe user reactions:** a user who stops sharing generated minutes and writes them by hand is probably unhappy; one who restates an action item may have seen it misrecognised; a viewer who finishes a recommended film got a better recommendation than one who quits after minutes.
- **Shadow execution:** if the model will replace a human, let it predict on production data without using its predictions, and compare with what the human did. Common for autonomous driving: the system proposes actions while the human drives. For meeting minutes: check whether the user creates the follow-up meetings the model would have scheduled.

More examples from the chapter, to show the range:

| System | Telemetry |
|---|---|
| Home value prediction | wait and see (accurate, slow); expert valuation (expensive) |
| Profanity filter on a blog | users complain about both kinds of mistake |
| Cancer prognosis from imaging | wait and see via medical records; how often radiologists overrule it |
| Automated music playlist | plays, skips, favourites |
| Friend tagging in photos | corrections in a good interface, helped by gamification |
| Emergency braking in an autonomous train | shadow execution against the driver; operator interventions; expert review |

**Trade-offs.** Telemetry designs differ in **accuracy**, **reliability**, **cost** and **latency**. Some give the true answer for every prediction or a sample; many give only a signal that correlates with accuracy (corrections, shares); some see only a subset of problems; some come free as a by-product, others need labelling budgets; some arrive in seconds, others in weeks. Production measures are therefore often proxies that cannot be compared directly with test-set accuracy, but they are good enough to **compare models in the same environment and follow trends over time**. Teams usually track several partial measures, each noisy, and read them together. Tracked per subpopulation, a correction rate's absolute value means little, but a sudden jump in one group stands out: a big improvement after an update, or a problem such as a silent change in the input data's format (schema drift).

**Evaluation data is also training data.** Labels collected in production, even partial or approximate, can train the next model (weak supervision, popularised by the Snorkel tool, learns from many low-quality labels). This drives the **machine-learning flywheel**: better product, more users, more data, better models, better product.

## Designing telemetry and quality measures

Each system needs custom telemetry. Kästner defines a measure in three parts:

1. **Measure:** the quality of interest, such as accuracy, recall or mean squared error, or a proxy such as the share of predictions corrected by users within an hour.
2. **Data collection:** what telemetry is collected and how: corrections from activity logs, five-star ratings, complaint counts, follow-up meetings in the calendar; and whether it is sampled, anonymised or aggregated.
3. **Operationalisation:** how the measure is computed from the data. Counting complaints is easy; a correction rate that means "bad summary" must separate real corrections from users adding notes about things discussed after the meeting.

For proxies especially, writing this down is what lets anyone interpret the number correctly.

**Implementing it** uses the observability infrastructure of [[EPRM-Book Ch13 - Planning for Operations]]. Developers add code that produces telemetry: log events through a logging library (loguru and log4j add timestamps and severity levels and write to files; client devices may send logs to a server later), or record numbers with Prometheus counters and histograms ([[EPRM-L05 - Telemetry and CI-CD]]). In the meeting example, the server logs each language-model call with a pointer to its transcript, and the web editor reports each edit to a summary.

Analyses are **time-series** and run over **sliding windows**, so the measure tracks the current state and a change shows up quickly: corrections in the last thirty minutes, average inference latency over the last five. Observability tools express them as declarative queries. Results go on dashboards such as Grafana, with alerts on thresholds.

**Scaling telemetry.** Telemetry can stress networks, storage and analysis. Decide how much to collect and how long to keep it: **sample** a subset, or store **extracted features** instead of raw inputs (no one wants to keep all raw video from every call). Rare events or uneven subpopulations may need adaptive sampling. Old data can go to a data lake or be dropped after the monitoring window, say two months.

**Privacy.** Telemetry contains user data: a log of edits to meeting summaries holds excerpts of meetings. Sometimes the right choice is not to collect it, even if it would be useful. Zoom, for example, retracted a policy change allowing training on customer data after a public backlash. Federated learning keeps models and data on devices (smart keyboards), which limits telemetry, often to anonymised aggregates.

## Architecture and interface shape telemetry

**Deployment architecture.** A server-based system already has the data; a dashcam app that detects dangerous driving will not upload all its video. Devices with slow, expensive or missing connections can collect telemetry locally, compress or analyse it, and upload occasionally, trading data volume, computation and delay.

**User-interface design.** Prompting users is intrusive; observing behaviour (edits, clicks) is less accurate but far more plentiful. The interface decides what you can observe. Summaries emailed to the host give almost nothing beyond a survey link; summaries in a web editor that links each part to the recording and makes proofreading easy invite corrections that become telemetry. Easy correction, notifications and gamification (points for most corrections) do the same for photo tags.

## Experimenting in production

With telemetry in place you can change things on purpose and watch the reaction. Experiments find what intuition misses: a small change to how Bing showed ads raised revenue by about 12 percent without hurting engagement, and it was one of thousands of experiments that year, few with strong results. For meeting minutes, which prompts work best is far from obvious, and production allows far more trials than manually checking a few examples.

### A/B experiments

Medical and psychology experiments split participants into a **treatment** group and a **control** group and compare outcomes; recruiting enough comparable participants is hard and expensive. An online service with many users has them already: split current users, show the groups different versions, and you may have thousands or millions of participants at no recruitment cost. (Companies rarely ask consent, and there is no government oversight comparable to research ethics in academia; it is common practice regardless.) Large random groups make imbalance unlikely and detect small effects, and more users make more experiments possible: another flywheel. Controlled experiments in production are called **A/B experiments**. See also [[Online and Offline Evaluation]].

**Three ingredients:**

1. **Variants.** Either deploy two versions and route users at the network level with a **load balancer**, or put both in one application behind a **feature flag**: a boolean that picks one of two code paths, enabled per user. Flags should be tracked, documented and removed after the experiment.

   ```text
   if features.enabled(userId, "new_model_experiment5"):
       new feature extraction; predict with the new model
   else:
       old feature extraction; predict with the old model
   ```

2. **Mapping users to variants.** **Random** assignment avoids biased groups (all the most active users in one). **Stable** assignment keeps a user in the same group across page reloads. A hash does both: `hash(userId) % 100 < 10` selects a stable 10 percent. Samples can be stratified: 50 percent of beta users, 90 percent of internal developers ("dogfooding"), 0.1 percent of normal users. Without accounts, try to recognise repeat users, for example by IP address.
3. **Telemetry per variant.** Every measured action must be traceable to its group: through the user-to-variant mapping, or by writing the variant into each logged event.

**Statistics.** Raw comparisons mislead. If 15 percent of 2,158 control users correct their minutes against 10 percent of 20 treatment users, the apparent one-third improvement could be noise. The more samples per group and the larger the difference, the more confident you can be; with groups of tens of thousands (0.5 percent of a big user base), tiny effects become detectable. The **t-test** is the common check that two samples differ beyond chance; its assumptions matter little with the large samples A/B tests have. Dashboards show effect size and confidence. Overlapping experiments need designs that detect interaction effects (two experiments together changing behaviour in a way neither does alone), or each user in at most one experiment.

**Minimising exposure.** Put as few users in the treatment as needed, since a bad variant (wrong follow-up meetings, misreported decisions) annoys or harms them; but smaller effects need more participants. Run long enough to cover daily and weekly cycles and get past **novelty effects** (users engage with something just because it is new); many practitioners suggest at least a week. Power analysis (calculating how many users are needed to detect an effect of a given size) gives sample sizes in theory; in practice people use about 0.5 to 10 percent of users and run until results are significant. Big companies run hundreds of experiments without exposing more than 1 percent of users to any one.

**Infrastructure.** A few feature flags, a hard-coded mapping and a t-test are enough to start. Investing in infrastructure makes experimenting easy and frequent; vendors call this **continuous experimentation**, by analogy with CI/CD. Services such as LaunchDarkly, split.io and Flagsmith manage flags, show results, end experiments when results are confident or problems appear, and adjust group sizes.

### Canary releases

The name comes from canaries carried into coal mines: more sensitive to carbon monoxide, they died before the gas reached levels lethal to miners. A **canary release** uses the A/B infrastructure as a safety net for a change you intend to ship. The release goes first to a small treatment group; if telemetry (with the same statistics) says it performs worse, it is rolled back and everyone returns to the old version; if it performs as well or better, it goes to more users. A typical path: internal users, beta users and under 1 percent of normal users, then 5 percent, 20 percent, everyone. The whole process can be automated. The worst problems surface early, and smaller degradations surface before everyone is affected.

Technically it is the same machinery as A/B testing (feature flags or load balancers, treatment and control groups, telemetry), with one difference: the user-to-variant mapping changes over time depending on the results. This links telemetry to the continuous deployment covered in the lecture ([[CI-CD]]).

### Other experiments

- **Shadow release:** run old and new side by side, show users only the old one's output. Shows whether the new one is stable, fast and affordable, how often the two models agree, and, if some labels arrive, which is more accurate. Used for autonomous driving against human drivers.
- **Blue/green deployment:** both versions are deployed, and a load balancer or feature flag switches **all** traffic to the new one at once. Avoids running mixed versions in parallel, but exposes everyone to any problem.
- **Chaos engineering:** deliberately inject faults in production and watch the effect through telemetry. Netflix's tool takes down servers and checks whether users' streams were interrupted, testing robustness at a realism no test environment matches. Extended to ML, it tests the infrastructure: would we notice if a stale model were released? Would quality suffer if the model were 10 percent less accurate or 15 percent slower?

| | Who sees the new version | Purpose |
|---|---|---|
| A/B experiment | a random share, fixed | learn whether a change improves things |
| Canary release | a growing share, or none after rollback | ship safely |
| Shadow release | nobody | test stability and agreement |
| Blue/green | everyone at once | clean switch, no mixed versions |

## Experimenting responsibly

- **Minimise the blast radius:** plan experiments so bad outcomes stay limited; test offline first and keep treatment groups at the needed minimum; isolate chaos experiments to few users or subsystems.
- **Change deployments fast:** aborting a release or sending all treatment traffic back must be quick, which needs well-tested operations infrastructure (automation, versioning, containers, load balancers).
- **Automate:** an on-call operator hunting for the right rollback script can make things worse; automation also ends experiments once results are confident and starts the next.
- **Remember the users are real people.** Experiments can harm users despite safeguards. Heavy A/B optimisation of a single measure such as ad clicks or engagement can find manipulative designs that exploit human biases and foster addiction; engagement-optimised social media feeds outrage and polarisation, and A/B tests favour infinite scrolling. Use a diverse set of outcome measures including user goals, and consider ethics reviews and research-ethics principles (respect for persons, beneficence and justice, from the Belmont Report).

## What to be able to do

- Explain why production is the best test data for a model, and what makes testing there risky.
- Distinguish system success measures from model quality measures, and explain why the second is harder.
- Describe the seven ways of learning prediction correctness in production and pick suitable ones for a system.
- Define a quality measure through measure, data collection and operationalisation.
- Explain sampling and privacy concerns in telemetry, and how architecture and interface design shape it.
- Describe the three ingredients of an A/B experiment, stable random assignment, and why statistics and exposure limits matter.
- Explain canary releases, shadow releases, blue/green deployments and chaos engineering, and how they differ.
- State the principles of responsible experimentation.

## Flashcards

> [!card]- Why is production data the best test data for a model?
> It is unseen and representative by definition, and always reflects the current distribution.

> [!card]- What is the main risk of testing in production?
> Quality problems reach real users and can cause real harm.

> [!card]- What does chaos engineering do?
> Deliberately injects faults, like killing servers, and observes the effect via telemetry.

> [!card]- Why is model quality harder to measure in production than system success?
> You need to know what the correct prediction would have been.

> [!card]- Why track fast measures such as time spent reading summaries, besides subscriptions?
> Subscriptions react in weeks or months; behaviour measures react in minutes.

> [!card]- Why design feature-level success measures?
> System success is hard to attribute to one component, such as meeting summaries.

> [!card]- What is the wait-and-see strategy?
> For predictions about the future, record the actual outcome later and compare.

> [!card]- What is a weakness of wait and see besides delay?
> The prediction can influence the outcome it predicts.

> [!card]- What are the costs of crowd-sourcing labels for production data?
> Continuous labelling expense and possible privacy concerns.

> [!card]- What does a complaint button never tell you about model quality?
> Positive feedback.

> [!card]- Why are recorded corrections a noisy quality signal?
> Unedited output may still be wrong, and edits may add unrelated information.

> [!card]- How does shadow execution differ from a shadow release?
> Shadow execution compares the model with a human's decisions; a shadow release compares new and old model.

> [!card]- On which four dimensions do telemetry designs trade off?
> Accuracy, reliability, cost, latency.

> [!card]- What are proxy quality measures in production good for, if not absolute accuracy?
> Comparing models in the same environment and following trends.

> [!card]- What is the machine-learning flywheel?
> Better product, more users, more data, better models, better product.

> [!card]- What three parts define a quality measure, per Kästner?
> Measure, data collection, operationalisation.

> [!card]- Why do telemetry analyses use sliding windows?
> So the measure tracks the current state and a change shows up quickly.

> [!card]- How can you reduce telemetry volume?
> Sample a subset, or store extracted features instead of raw data.

> [!card]- How can interface design improve model-quality telemetry?
> Making corrections easy turns user behaviour into quality signals.

> [!card]- What are the three ingredients of an A/B experiment?
> Variants, a user-to-variant mapping, telemetry per variant.

> [!card]- What is a feature flag?
> A boolean switching between code paths, enabled per user.

> [!card]- Why should A/B assignment be both random and stable?
> Random avoids biased groups; stable keeps users in one variant across visits.

> [!card]- How does hashing the user ID help A/B assignment?
> It gives a stable, effectively random group, like hash mod 100 below 10.

> [!card]- In an A/B test, why is a 10 percent correction rate among 20 treatment users against 15 percent among 2,158 controls weak evidence?
> The treatment group is too small; the difference may be noise.

> [!card]- Which statistical test is common for A/B results?
> The t-test.

> [!card]- What is a novelty effect?
> Users engage with a feature just because it is new.

> [!card]- How long do practitioners often suggest running an A/B test?
> At least a week.

> [!card]- What is continuous experimentation?
> Infrastructure that makes running production experiments routine, by analogy with CI/CD.

> [!card]- What is a canary release?
> A release shown to a small group first, widened or rolled back based on telemetry.

> [!card]- How does a canary release differ technically from an A/B test?
> Its user-to-variant mapping changes over time with the results.

> [!card]- What is a shadow release?
> The new version runs in parallel but users only see the old one's output.

> [!card]- What is a blue/green deployment?
> Both versions deployed, all traffic switched to the new one at once.

> [!card]- What is the downside of blue/green over canary?
> Every user is exposed to problems at once.

> [!card]- What does "minimise the blast radius" mean?
> Plan experiments so bad outcomes affect as few users as possible.

> [!card]- Why can heavy A/B optimisation be harmful?
> Optimising one measure like engagement can find manipulative, addictive designs.

## Links

- **Course:** [[EPRM - Overview|Course overview]]
- **Lecture:** [[EPRM-L05 - Telemetry and CI-CD]] (the telemetry toolbox, system, data and business monitoring, CI/CD)
- **Previous chapter used for this week:** [[EPRM-Book Ch13 - Planning for Operations]] (observability infrastructure, automated deployments)
- **Earlier reading by the same author:** [[EPRM-Book Ch10 - Deploying a Model]] (why experimenting is easier server-side)
- **Concepts:** [[ML Monitoring]] · [[Data Drift]] · [[CI-CD]] · [[Online and Offline Evaluation]] · [[MLOps]]
- **Source:** Christian Kästner, *Machine Learning in Production: From Models to Products* (MIT Press), Chapter 19 "Testing and Experimenting in Production", online edition, https://mlip-cmu.github.io/book/19-testing-and-experimenting-in-production.html (CC BY-NC-ND 4.0). The feature-flag sketch is adapted from the chapter. Chosen as the chapter matching the week 5 lecture; the Canvas readings page was not checked.
- **Further (cited in the chapter):** Kohavi, Tang and Xu, *Trustworthy Online Controlled Experiments* (Cambridge University Press, 2020); Hulten, *Building Intelligent Systems* (Apress, 2018), Chapter 15 "Intelligent Telemetry"; Warner and Davidovič, "Canarying Releases", in *The Site Reliability Workbook* (O'Reilly, 2018); Bernardi, Mavridis and Estevez, "150 Successful Machine Learning Models: 6 Lessons Learned at Booking.com" (KDD 2019); Meinicke et al., "Exploring Differences and Commonalities between Feature Flags and Configuration Options" (ICSE-SEIP 2020).
