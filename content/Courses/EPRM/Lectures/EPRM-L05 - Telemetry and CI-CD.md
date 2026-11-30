---
type: lecture
course: 5204EPRM6Y
week: 5
lecture: 5
date: 2026-11-25
book_sections: ["Kästner Ch13: Planning for Operations", "Kästner Ch19: Testing and Experimenting in Production"]
topics:
  - "[[ML Monitoring]]"
  - "[[Data Drift]]"
  - "[[CI-CD]]"
  - "[[Development, Acceptance and Production Environments]]"
  - "[[GitFlow]]"
  - "[[Docker]]"
  - "[[MLOps]]"
status: complete
---

# EPRM-L05: Telemetry and CI/CD

> [!abstract] In short
> Once a model is deployed, how do you find out that it has stopped working, ideally before a user does? And how do you ship the next change without deploying by hand? The first answer is **telemetry**: the system reports on itself through **logs**, **metrics**, **dashboards** and **alerts**, covering three layers: the **system** (is it up and fast?), the **data** (has the input or output distribution drifted?) and the **business** (is it still earning its keep?). ML needs this more than ordinary software because a drifting model fails silently: it keeps answering, just worse. The second answer is **CI/CD**: continuous integration checks every change before it may merge into a long-living branch, and continuous deployment ships each accepted merge to that branch's environment.
>
> There is no written exam: this feeds Assignment 5 (adding complete metrics and dashboarding) and the course project.

## Is it still working?

[[EPRM-L04 - Deployment Patterns|Week 4]] ended with a model behind an API and a training DAG that refreshes it. The lecturer, Kemal Yesilbek, now asks: **how will you learn that your system is failing, possibly silently?**

Three obvious answers, and why each falls short:

- **Check the logs or status every day.** A problem that starts at 09:05 waits until tomorrow's check, and logs only show what someone thought to log.
- **Send a mock request every hour.** This tells you the API answers (like week 4's `/health` endpoint), not whether the answers are still any good.
- **Users will reach out.** By then the damage is done, and many users leave without complaining.

All three are **reactive**: no complaints means no problem, checks are casual or manual, and nobody has a deep picture of normal operation. **Proactive** monitoring instead captures errors and abnormal activity automatically and alerts engineers immediately.

## Why ML systems need telemetry

**Telemetry** is the data a running system produces about its own behaviour so it can be observed from outside. Christian Kästner, author of the course book *Machine Learning in Production*, calls the same goal **observability** ([[EPRM-Book Ch13 - Planning for Operations]]). Yesilbek gives four reasons ML systems need it:

- **Reactive is too late.** Hearing about a failure from users is a terrible user experience, and important systems cannot be down for long.
- **ML may fail silently.** A crash is loud: an exception, a 500, a dead container. A model whose input data has **drifted** away from its training data crashes nothing: it keeps returning predictions with status 200, quietly getting worse, until it is too late. See [[Data Drift]].
- **The world is dynamic.** When the world changes, the data changes (a new payment method, a pandemic). Systems you depend on will have downtime, and the problem the model solves may shrink or disappear.
- **Deploy and forget.** Teams have to keep building new things, so they need to deploy, move on, and trust that an alert will come in when something needs them. See [[ML Monitoring]].

## The telemetry toolbox

Four tools: **logs** record individual events, **metrics** record numbers about the system over time, **dashboards** show the numbers, **alerts** tell someone when the numbers look bad.

### Logs

A **log** is text describing what the program will do or has done, one entry per operation, possibly with data (metadata, a user ID), usually kept raw for later analysis or debugging. Each entry has a **level** saying how serious it is. Python's standard `logging` module defines five:

| Level | Meaning |
|---|---|
| `DEBUG` | Detailed information, usually only of interest when diagnosing a problem |
| `INFO` | Confirmation that things are working as expected |
| `WARNING` | Something unexpected happened, or a problem may come soon (e.g. disk space low); the software still works |
| `ERROR` | A more serious problem: the software could not perform some function |
| `CRITICAL` | A serious error: the program itself may be unable to continue |

A logger has a minimum level, so the same code can be chatty in development (`DEBUG`) and quiet in production (`INFO`).

An example from the course code, the model-loading function of the week 4 API (quoted as is, typo included):

```python
logger = logging.getLogger(__name__)

@cache
def get_model() -> Model:
    logger.debug(f"Setting MLFlow Tracing URI to {run_config.mlflow_tracking_uri}.")
    mlflow.set_tracking_uri(run_config.mlflow_tracking_uri)
    run_id = get_latest_run_id(run_config.run_name)
    logger.info(f"Loading model with run id {run_id}")
    model = Model()
    model.load_model_from_mlflow(run_id)
    logger.info(f"Model loaded from with run id {run_id}")
    return model
```

The tracking URI only matters when debugging, so it is `DEBUG`; which [[MLflow]] run the model came from is what you need in production when predictions change, so it is `INFO`.

**Logging 101**, three rules:

- **Do not use `print`.** A print has no level, no timestamp, no logger name, and cannot be filtered or redirected by configuration. (Kästner is more lenient here; see [[EPRM-Book Ch13 - Planning for Operations]].)
- **Do not log sensitive information.** Logs get copied to central systems, kept for a long time and read by many people. Passwords, tokens and personal data do not belong in them.
- **Log operations, not every single line.** "Model loaded from run X" is useful; a line per loop iteration buries the useful entries and costs storage.

**Log aggregator.** Many services with several running copies each write logs in many places. A **log aggregator** collects the logs from all applications into one database, to be searched and analysed together (examples: LogStash, Fluentd, Loki).

### Metrics

A **metric** is a number recorded at a higher level than a log line: instead of a line per request, a count of requests. Metrics are for information that cannot be calculated from logs, or would be too complex to, and should give engineers a confident view of the system's state.

Prometheus (an open-source monitoring system, explained further on) defines three basic metric types:

> [!definition] Metric types
> - **Counter:** monotonically increasing (it only goes up, or resets to zero on restart). E.g. number of requests, number of rows processed.
> - **Gauge:** a number that can go up or down. E.g. CPU utilisation, PSI.
> - **Histogram:** numeric values sorted into bins. E.g. latency, predicted probabilities.

- A **counter**'s raw value ("12,481 requests since start") means little; you look at its **rate**, such as requests per second. (From the Prometheus documentation: since a counter only goes up, any drop can only mean a restart, so rate calculations treat it as a reset to zero.)
- A **gauge** is read as its current value: memory in use now, queue length now.
- A **histogram** keeps the **distribution**. For latency that matters because an average hides the slow tail: if 99% of requests take 50 ms and 1% take 3 s, the average is about 80 ms and looks fine, while one request in a hundred waits 3 s. A histogram gives percentiles (the 95th percentile latency), and for predicted probabilities it shows the shape of the model's output, which is how an output shift becomes visible.

**PSI**, the gauge example in the definition box, is the **population stability index**: how far a feature's current distribution has moved from its training distribution ([[Data Drift]] has the formula). It rises and falls as data shifts, so it is a gauge.

**Time-series database.** Metrics are collected in a **time-series database** (TSDB), built for values indexed by time: its query language and storage suit questions like "the rate over the last 5 minutes" or "compared with yesterday", which is what metric questions almost always are.

### Dashboards

A **dashboard** visualises metrics. A good one is intuitive: **a single look should be enough to grasp the status of the system**. Monitoring dashboards usually differ from business intelligence dashboards:

| | Engineering dashboard | Business dashboard |
|---|---|---|
| Information | low-level | high-level |
| About | the system | operations or business |
| Visualisation | complex is fine | avoid complex calculations and charts |

A typical engineering dashboard shows requests per server, CPU, memory and latency percentiles. The dashboarding tool (Grafana, for example) does not hold the metric data: it queries the metric store and draws the results.

### Alerts

An **alert** notifies the responsible team or engineer of a potential issue. Alerts differ in severity (**warning** or **critical**) and in whether they are right: a **false positive** fires when nothing was wrong.

Alerts go out by any channel, most often **email**, **instant messaging**, **SMS** or a **phone call**. A common practice (from outside the course) is to match the channel to the severity: a warning can wait in a chat channel, a production outage at 03:00 needs a phone call or SMS.

They are handled by an **alert manager**, which **fires** alerts when a rule's condition holds, lets users **manage** them (silence one during planned maintenance, mark it resolved), and **escalates** an alert nobody responds to.

> [!warning] Alert fatigue
> Too many alerts and people start ignoring them, including the real ones. Too few and issues go uncaptured. From outside the course: severity lets only critical alerts interrupt someone, and an alert manager cuts the noise by deduplicating repeats (Alertmanager, per its documentation) and silencing alerts during planned work. A common rule from site reliability practice (from outside the course): only alert on something a person has to act on.

### How the pieces fit: Prometheus

The reference architecture is **Prometheus**, an open-source monitoring system and time-series database (the course repository's `infra/` folder has its configuration):

```mermaid
flowchart TD
  T["Services and exporters<br/>(Prometheus targets)"] -->|metrics pulled| R
  S[Short-lived jobs] -->|push metrics at exit| PG[Pushgateway]
  PG -->|metrics pulled| R
  subgraph PS[Prometheus server]
    R[Retrieval] --> DB[(TSDB)]
    DB --> H[HTTP server]
  end
  H -->|push alerts| AM[Alertmanager]
  AM -->|notify| N[PagerDuty, email, ...]
  V["Grafana, Prometheus web UI,<br/>API clients"] -->|PromQL queries| H
```

How to read it:

- Prometheus **pulls** (scrapes): at a fixed interval it requests the current metric values from each **target**, a service that exposes its metrics over HTTP, and stores them in its **TSDB** on the Prometheus server's disk. An **exporter** is a small program that exposes another system's metrics (a database's, a machine's) in this form.
- A **short-lived job** (a batch task like an [[Apache Airflow]] task) may be gone before the next scrape, so it **pushes** its metrics at exit to the **Pushgateway**, which holds them for Prometheus to pull.
- **PromQL** is Prometheus's query language. Grafana dashboards are PromQL queries drawn as charts.
- Prometheus evaluates alert rules and **pushes** firing alerts to **Alertmanager**, which notifies people, for example through PagerDuty (an on-call paging service), and per its documentation deduplicates repeats.

So in the toolbox: Prometheus is the metric collector and TSDB, Grafana the dashboard, Alertmanager the alert manager. Logs travel separately, to a log aggregator.

## How much telemetry do you need?

**It depends on criticality.**

- A **low-impact pipeline**, such as one that generates an insignificant quarterly report, may need only basic system and drift monitoring.
- A **mission-critical system** needs everything, in detail, plus an **incident response plan** (who does what when something goes wrong; see [[EPRM-Book Ch13 - Planning for Operations|Ch13]]) and a **24-hour on-call rota**.

A 2025 maturity framework for ML system quality (Castelli, Chouliaras and Goldenberg) requires ML performance monitoring from level 3 of 5 and full monitoring (performance, feature drift, metrics) only at level 5, since ML systems have many points of failure. A fully automated pipeline is required from level 4, because automation cuts the chance of human error.

## What to monitor

Three layers, from the machine up to the money.

**System monitoring** watches the infrastructure and the general system, without knowing what the application computes or what data it handles. It is the same for an ML service as for any web service.

- **Infrastructure:** CPU and memory utilisation, latency.
- **Application:** request count, error codes (how many 4xx and 5xx responses), uptime.
- **Configuration:** the model version being served, environment-specific settings.

The model version ties a change in behaviour to a deployment: if errors rise at 14:02 and the version changed at 14:01, you know where to look. After week 4's hot reload (swapping in a new model while the service keeps running), the model can change without a restart.

**Data monitoring** watches the input data and the model's output. It is mostly about **drift detection**, and it is where the silent errors happen.

- **Input data:** number of rows, data size, cardinality (how many distinct values a column has), distribution, data quality checks (missing values, out-of-range values).
- **Features:** distribution shift against the training data.
- **Output:** probability shift and output distribution shift. If a fraud model that used to flag 1% of transactions now flags 6%, either fraud has exploded or something upstream changed.

A drop in row count catches a broken upstream pipeline; a feature shift catches a changed world or upstream encoding; an output shift catches both. None of these needs labels, so they warn first: the true outcome often arrives weeks later, if ever.

**Business monitoring** watches the KPIs (key performance indicators) and proxies for whether the system succeeds at its purpose.

- **Business KPIs:** money, and use-case specific KPIs (conversions, fraud losses, time saved).
- **Model performance:** predictive performance on production data, which needs the correct answers; ways to get them are in [[EPRM-Book Ch19 - Testing and Experimenting in Production]].
- **A/B tests:** the results of experiments comparing variants on real users, also in Ch19.

| | System | Data | Business |
|---|---|---|---|
| Question | Is it up and fast? | Is it seeing what it was trained for? | Is it doing its job? |
| Catches | crashes, overload, bad deployments | drift, broken upstream data | slow value loss, a model that works but does not help |

## CI/CD: changes without manual deployments

### Recap: environments and GitFlow

[[EPRM-L03 - Containerization and Software Engineering Processes|Week 3]] set up the frame: three environments in sequence, development (Dev), acceptance (Acc, a production replica) and production (Prod, live, with users, at scale), all with the same tech stack ([[Development, Acceptance and Production Environments]]). You work against Dev directly, but code reaches Acc and Prod only through continuous deployment. [[GitFlow]] decides what goes where: two long-living branches, **main** pointing to Prod and **develop** to Acc, so the state of each branch is the state of its environment. Feature branches carry new features, refactoring and bug fixes. **Merging into main and develop is protected, and a merge triggers CD against the target environment.**

### From release days to releasing as you code

On an old-style release day, weeks of everyone's changes were merged bluntly; conflicts and bugs surfaced all at once, and quality control and deployment were done by hand. Now teams release as they code: changes merge automatically once automatic quality control passes, and deployment is automatic too. That is **CI** (continuous integration) and **CD** (continuous deployment). See [[CI-CD]].

### CI: continuous integration

> [!definition] Continuous integration
> Integrating (merging) each change into the long-living branches, checking automatically whether the new code integrates with the existing code: are there conflicts (the git provider detects these), and does it pass the quality checks? **A code change is rejected if it does not pass CI.**

Most CI pipelines include:

- **The full test suite:** [[Unit Testing|unit]] and [[Integration Testing|integration tests]] (in week 3's Compose setup, the test container's non-zero exit code fails the pipeline).
- **Building the Docker image or package:** if it does not build on a clean machine, it does not merge.
- **Formatting checks** against the agreed formatter and linter rules.
- **Security checks,** such as scanning dependencies for known vulnerabilities.
- **Other standards checks** the team agreed on.

How "rejected" is enforced (from GitHub's documentation, outside the course): a protected branch can be configured to require passing CI checks and an approved review before merging, which is what week 3's "merging is protected" means in practice. Kästner on what CI guarantees: [[EPRM-Book Ch13 - Planning for Operations]].

### CD: continuous deployment

> [!definition] Continuous deployment
> Automating deployments: any time code is accepted and merged into a long-living branch that targets an environment, deployment to that environment is triggered automatically. Passing CI is a prerequisite. We do not want to deploy manually.

Most CD pipelines have two steps: **build the Docker image** and **deploy it directly** to the target environment (what "deploy" involves is in [[EPRM-Book Ch13 - Planning for Operations|Ch13]]).

A naming point from outside the course: "CD" also stands for **continuous delivery**, where every change that passes CI is ready to deploy but a person presses the button for production. Here CD means continuous deployment: no button.

Put together with GitFlow:

```mermaid
flowchart LR
  F[feature branch] -->|pull request| C1{CI}
  C1 -->|fail| X[change rejected]
  C1 -->|pass and approved| DV[develop]
  DV -->|CD| ACC[Acc]
  DV -->|cut| RB[release branch]
  RB -->|pull request| C2{CI}
  C2 -->|pass and approved| M[main]
  M -->|CD| PRD[Prod]
```

A hotfix branch, cut from main for an urgent production bug, goes through the same CI and its merge into main deploys to Prod too.

### Someone has to run the pipelines

CI/CD pipelines are scripts, and scripts run on some machine. **We need to build the pipelines, and we need to run them.** The course uses **GitHub Actions**, GitHub's built-in CI/CD service (the course repository's runs are at `github.com/kemalty/uva-mlprod-code/actions`). A GitHub Actions workflow is a YAML file in `.github/workflows/`, triggered by events such as a pull request, whose jobs run as steps on fresh machines.

## How the two halves connect

CI/CD makes deploying cheap, so teams deploy often, and telemetry makes that safe: after each deployment the dashboards show whether latency, errors, input distributions and KPIs stayed where they were. A **canary release** joins the two: the new version goes to a small share of users first, and telemetry decides whether the rollout continues or reverts ([[EPRM-Book Ch19 - Testing and Experimenting in Production]]). Together they close the [[MLOps]] loop from [[EPRM-L01 - Data Roles, ML Lifecycle, Clean Code and Unit Testing|week 1]]: what monitoring finds feeds the next change, and CI/CD carries it back to production.

## What to be able to do

- Explain why reactive checks miss problems in an ML system, and give the four reasons for telemetry, especially silent failure through drift.
- Describe logs, metrics, dashboards and alerts: what each is for and where each is collected (log aggregator, time-series database, dashboarding tool, alert manager).
- Pick log levels, and apply the three logging rules.
- Define counter, gauge and histogram, and choose the right type for a quantity.
- Tell an engineering dashboard from a business dashboard.
- Explain alert severity, false positives, alert managers and alert fatigue.
- Read the Prometheus architecture: pull scraping, Pushgateway, TSDB, PromQL, Alertmanager, Grafana.
- Scale monitoring to a system's criticality.
- List what system, data and business monitoring each cover, and say which one catches silent failures.
- Explain CI and CD, what their pipelines usually contain, and how they plug into GitFlow and Dev, Acc, Prod.

## Exam questions

> [!exam]- Your fraud API has been live for three months. Each day someone checks the logs, a script sends a mock request every hour, and support forwards user complaints. Why is this not enough for an ML system, and what would a proactive setup do instead?
> **Key points:** these checks are reactive and slow; a mock request only shows the service answers, not that predictions are good; ML fails silently, drift causes no crash; the world and dependent systems change; proactive: capture errors and abnormal activity, alert engineers immediately, so teams can deploy and forget.
>
> All three checks are reactive: they assume no complaints means no problem, rely on manual or casual checks, and give no deep picture of normal operation. A problem can run for a day before the log check, and many users leave without complaining, which is a terrible user experience for a system that should not be down long. The hourly mock request proves the API answers, which catches crashes, but an ML model fails silently: when input data drifts away from the training data the API still returns predictions with status 200, only worse ones, and nothing in the logs says so. The world keeps changing (new payment methods, a pandemic), and systems the API depends on will have downtime. A proactive setup instruments the system so it reports errors and abnormal activity itself, through logs and metrics on the system, the data and the business, shows them on dashboards, and alerts engineers immediately when something looks wrong. That also lets the team move on to new work and trust that an alert will call them back.

> [!exam]- Name the four tools of telemetry. For each, say what it is for and what usually collects or handles it.
> **Key points:** logs: text per operation, raw, for debugging, collected by a log aggregator; metrics: high-level numbers for what logs cannot easily give, stored in a time-series database; dashboards: visualise metrics so one look gives the status; alerts: notify the responsible people, handled by an alert manager.
>
> Logs are text entries describing what the program will do or has done, one per operation, possibly with data such as a run ID; they are kept raw for later analysis and debugging, and a log aggregator collects them from all applications into one place. Metrics are numbers recorded at a higher level (counters, gauges, histograms) for information that cannot be computed from logs or would be too complex to; a time-series database such as Prometheus collects them, since its storage and query language are built for questions over time. Dashboards visualise metrics; a good one shows the state of the system at a glance, and the tool (such as Grafana) queries the metric store. Alerts notify the responsible team about a potential issue by email, messaging, SMS or phone; an alert manager fires them, lets people silence or resolve them, and escalates unanswered ones.

> [!exam]- Which metric type (counter, gauge or histogram) would you use for each of: requests served, current memory use, prediction latency, the PSI of a feature, predicted probabilities? Explain why.
> **Key points:** counter only increases, read as a rate: requests; gauge goes up and down, read as current value: memory, PSI; histogram bins values to keep the distribution: latency, probabilities; averages hide the slow tail; output distribution shows output shift.
>
> Requests served is a counter: it only increases, and what you look at is its rate, such as requests per second. Current memory use is a gauge, a value that can go up or down and is read as it is now. The PSI of a feature, which measures how far its distribution has moved from training, is also a gauge, since it rises and falls as data shifts. Prediction latency is a histogram: values are sorted into bins so the whole distribution is kept, and percentiles such as the 95th can be read off; an average would hide a slow tail affecting a minority of requests. Predicted probabilities are a histogram too: the shape of the output distribution is what reveals a probability or output shift.

> [!exam]- Describe system, data and business monitoring for an ML service, with examples. Which of the three would notice a model degrading because its input data drifted?
> **Key points:** system: infrastructure, application, configuration; data: input, features, output, mostly drift; business: KPIs, predictive performance, A/B results; drift is caught by data monitoring, with no labels needed.
>
> System monitoring covers the infrastructure and the general system, without knowing what the application computes or what data it handles: CPU and memory utilisation and latency; request counts, error codes and uptime; and configuration such as the served model version and environment settings, so behaviour changes can be tied to deployments. Data monitoring covers the input data and the model's output, and is mostly drift detection: the number of rows and data size, cardinality and distributions, data quality checks, shifts in feature distributions against training, and shifts in the predicted probabilities and output distribution. Business monitoring covers whether the system succeeds at its purpose: business KPIs, the model's predictive performance on production data, and A/B test results. Drift is caught by data monitoring: the system layer looks healthy because nothing crashes, and business metrics react late or need labels that arrive weeks later, while feature and output distributions change as soon as the data does.

> [!exam]- What is alert fatigue, and how do severity levels and an alert manager help avoid it?
> **Key points:** too many alerts get ignored, too few miss issues; alerts differ in severity (warning or critical); an alert manager fires, silences, resolves and escalates; false positives add noise.
>
> Alert fatigue is what happens when a team gets so many alerts that it stops paying attention, so real problems are missed among the noise; the opposite failure, too few alerts, leaves issues uncaptured. Alerts differ in severity, warning or critical, and some are false positives that fire when nothing was wrong, which adds to the noise. An alert manager handles alerts centrally: it fires them when a rule holds, lets people silence alerts during planned work and mark them resolved, and escalates alerts nobody acts on so real issues are not lost. Beyond the course material, severity can be used so only critical alerts interrupt someone while warnings wait, and alert managers such as Alertmanager also deduplicate repeats. A common rule from practice, from outside the course: only alert on what a person has to act on.

> [!exam]- How much telemetry does a system need? Compare a pipeline that produces an internal quarterly report with a mission-critical fraud detection service.
> **Key points:** depends on criticality; low-impact: basic system and drift monitoring; mission-critical: everything, in detail; plus an incident response plan and a 24h on-call rota; maturity frameworks require monitoring only at higher levels.
>
> The amount of telemetry depends on how critical the system is. A low-impact pipeline, such as one generating an insignificant quarterly report, can do with basic system monitoring and basic drift monitoring on its data. A mission-critical fraud service needs everything, in detail: system, data and business metrics, dashboards and alerts, plus an incident response plan saying what to do and who to call when something goes wrong, and a 24-hour on-call rota so someone can respond at night. A 2025 maturity framework for ML system quality reflects the same idea: monitoring of ML performance is required from the middle maturity level, and full monitoring of performance, feature drift and metrics only at the highest.

> [!exam]- Explain continuous integration and continuous deployment, what their pipelines usually contain, and how they work with GitFlow and the Dev, Acc and Prod environments.
> **Key points:** CI checks every change before it merges into a long-living branch: conflicts, full test suite, image or package build, formatting, security and other standards; failing CI rejects the change; CD deploys automatically when code merges into a branch that targets an environment, with CI as prerequisite: build the Docker image, deploy; develop to Acc, main to Prod; replaces release days and manual deployments.
>
> Continuous integration automatically checks whether a change can be integrated into a long-living branch: the git provider detects conflicts, and a pipeline runs the full test suite (unit and integration), builds the Docker image or package, and runs formatting, security and other standards checks. If CI fails, the change is rejected. Continuous deployment then automates deployment: whenever code is merged into a long-living branch that targets an environment, the pipeline builds the Docker image and deploys it there, with passing CI as a prerequisite, so nobody deploys by hand. With GitFlow, feature branches are merged into develop through pull requests that must pass CI and review; the merge deploys to acceptance, a replica of production. A release branch cut from develop is merged into main, again through CI, and that merge deploys to production; so does a hotfix branch merged into main. This replaces release days, blunt merges, manual quality control and manual deployments with small changes released as they are written. Someone still has to build and run the pipelines; the course uses GitHub Actions.

## Flashcards

> [!card]- What core question does telemetry answer?
> How will you learn that your system is (silently) failing?

> [!card]- Why does an hourly mock request not show that an ML API works?
> It shows the API answers, not that its predictions are still good.

> [!card]- What characterises reactive monitoring?
> No complaints means no problem; casual manual checks; no understanding of normal operation.

> [!card]- What characterises proactive monitoring?
> Errors and abnormal activity are captured, and engineers are alerted immediately.

> [!card]- Why can an ML system fail silently?
> Drift degrades predictions without any crash or error.

> [!card]- What does "deploy and forget" mean in the case for telemetry?
> Teams deploy and move on to new work until an alert calls them back.

> [!card]- Give three ways a dynamic world affects a deployed model.
> Data changes with the world; dependent systems go down; the problem may shrink or vanish.

> [!card]- What are the four tools of telemetry?
> Logs, metrics, dashboards, alerts.

> [!card]- What is a log?
> Text describing an operation the program will do or did, kept raw for analysis.

> [!card]- What are Python's five logging levels, from least to most severe?
> DEBUG, INFO, WARNING, ERROR, CRITICAL.

> [!card]- Which log level means "things are working as expected"?
> INFO.

> [!card]- Which log level means something unexpected happened but the software still works?
> WARNING.

> [!card]- Why not use print for logging?
> No level, timestamp or source, and it cannot be filtered or routed by configuration.

> [!card]- Why should logs never contain sensitive information?
> Logs are copied to central systems, kept long and read by many.

> [!card]- What does a log aggregator do?
> Collects logs from all applications into one place for analysis.

> [!card]- When should you record a metric instead of relying on logs?
> When the information cannot be calculated from logs, or would be too complex to.

> [!card]- What is a counter metric?
> A monotonically increasing number, such as requests served.

> [!card]- What is a gauge metric?
> A number that can go up or down, such as CPU utilisation.

> [!card]- What is a histogram metric?
> Numeric values sorted into bins, such as latency.

> [!card]- How do you usually read a counter?
> As a rate over time, such as requests per second.

> [!card]- Why record latency as a histogram instead of an average?
> The average hides a slow tail; a histogram gives percentiles.

> [!card]- What does PSI stand for in drift monitoring?
> Population stability index.

> [!card]- Why is PSI a gauge?
> It rises and falls as the data distribution shifts.

> [!card]- Why are metrics stored in a time-series database?
> Its storage and query language are built for time-indexed questions.

> [!card]- What makes a good dashboard?
> One look is enough to grasp the status of the system.

> [!card]- How does an engineering dashboard differ from a business dashboard?
> Low-level, system-related, complex visuals allowed; business ones are high-level and simple.

> [!card]- What four channels are most used for alerts?
> Email, instant messaging, SMS, phone call.

> [!card]- What does an alert manager do?
> Fires alerts, lets users silence or resolve them, escalates them.

> [!card]- What is alert fatigue?
> So many alerts that people ignore them, including real ones.

> [!card]- What is the risk of too few alerts?
> Issues go uncaptured.

> [!card]- Does Prometheus pull or push metrics from its targets?
> It pulls (scrapes) them.

> [!card]- Why does Prometheus have a Pushgateway?
> Short-lived jobs may exit before a scrape, so they push metrics there.

> [!card]- What is PromQL?
> Prometheus's query language, used by dashboards such as Grafana.

> [!card]- Which Prometheus component sends notifications such as email or PagerDuty?
> Alertmanager.

> [!card]- What decides how much telemetry a system needs?
> Its criticality.

> [!card]- What does a mission-critical ML system need beyond full monitoring?
> An incident response plan and a 24-hour on-call rota.

> [!card]- What does system monitoring cover?
> Infrastructure, application and configuration, without knowing what the model computes or the data it handles.

> [!card]- Why monitor the served model version?
> To tie a change in behaviour to a deployment.

> [!card]- What does data monitoring cover?
> Input data, feature distributions and model output, mainly for drift.

> [!card]- Which monitoring layer is where silent errors happen?
> Data monitoring.

> [!card]- Name four input-data characteristics to monitor.
> Row count or size, cardinality, distribution, data quality.

> [!card]- Why is data monitoring the first line of defence against drift?
> It needs no labels, which often arrive late or never.

> [!card]- What does business monitoring cover?
> Business KPIs, predictive performance, A/B test results.

> [!card]- What problems did release days cause?
> Many changes met at once: conflicts and bugs surfaced together, quality control and deployment were manual.

> [!card]- What does continuous integration (CI) do?
> Automatically checks each change before it merges into a long-living branch.

> [!card]- What happens to a change that fails CI?
> It is rejected.

> [!card]- What does a typical CI pipeline run?
> Full test suite, image or package build, formatting, security and standards checks.

> [!card]- What does continuous deployment (CD) do?
> Automatically deploys merged code to the environment its branch targets.

> [!card]- What is the prerequisite for continuous deployment?
> Passing CI.

> [!card]- What are the two usual steps of a CD pipeline?
> Build the Docker image, deploy it.

> [!card]- How does continuous delivery differ from continuous deployment?
> Delivery keeps every change deployable but a person triggers production; deployment is automatic.

> [!card]- What triggers continuous deployment to acceptance in GitFlow?
> A merge into develop that passed CI.

> [!card]- Why does frequent deployment through CD make telemetry more important?
> Each deployment can change behaviour, and telemetry shows whether it did.

## Links

- **Course:** [[EPRM - Overview|Course overview]]
- **Previous lecture:** [[EPRM-L04 - Deployment Patterns]] (the API and the training DAG being monitored here, `/health`, hot reload)
- **Earlier material this builds on:** [[EPRM-L03 - Containerization and Software Engineering Processes]] (Dev, Acc, Prod; GitFlow; pull requests; integration tests in Compose) · [[EPRM-L01 - Data Roles, ML Lifecycle, Clean Code and Unit Testing]] (the MLOps loop, operations as maintenance, monitoring and firefighting)
- **Reading notes:** [[EPRM-Book Ch13 - Planning for Operations]] · [[EPRM-Book Ch19 - Testing and Experimenting in Production]]
- **Concepts:** [[ML Monitoring]] · [[Data Drift]] · [[CI-CD]] · [[Development, Acceptance and Production Environments]] · [[GitFlow]] · [[Unit Testing]] · [[Integration Testing]] · [[Docker]] · [[MLflow]] · [[Apache Airflow]] · [[MLOps]]
- **Source:** lecture slides, "Week 5: Telemetry & CI/CD", Kemal T. Yesilbek, 25 November 2026. The deck has no speaker notes, and the two live coding parts were not recorded, so this note covers neither. The logging code is from the slides. Slide references: Python logging levels, https://docs.python.org/3/library/logging.html#logging-levels; Prometheus metric types and architecture, https://prometheus.io/docs/concepts/metric_types/, https://prometheus.io/docs/introduction/overview/; Castelli, Chouliaras and Goldenberg, "Maturity Framework for Enhancing Machine Learning Quality" (2025), https://arxiv.org/abs/2502.15758; course pipelines, https://github.com/kemalty/uva-mlprod-code/actions.
- **Readings:** the Canvas "Week 5: Readings" page could not be checked. Christian Kästner, *Machine Learning in Production*, Chapters 13 and 19, were chosen as the chapters matching this lecture, not confirmed as the assigned readings: https://mlip-cmu.github.io/book/13-planning-for-operations.html, https://mlip-cmu.github.io/book/19-testing-and-experimenting-in-production.html.
- **Further (used for the additions marked as from outside the course):** Prometheus documentation, https://prometheus.io/docs/; GitHub Actions documentation, https://docs.github.com/en/actions; GitHub protected branches, https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches.
