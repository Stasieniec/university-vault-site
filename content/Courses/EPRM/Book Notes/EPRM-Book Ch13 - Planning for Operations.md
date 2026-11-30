---
type: book-chapter
course: 5204EPRM6Y
# Chosen as the chapter matching EPRM-L05; not confirmed as an assigned week 5 reading (Canvas readings page not checked).
book: "Machine Learning in Production: From Models to Products"
chapter: 13
sections: ["Service-Level Objectives", "Observability", "Automating Deployments", "Infrastructure as Code and Virtualization", "Orchestrating and Scaling Deployments", "Elevating Data Engineering", "Incident Response Planning", "DevOps and MLOps Principles", "DevOps and MLOps Tooling"]
topics:
  - "[[ML Monitoring]]"
  - "[[CI-CD]]"
  - "[[MLOps]]"
  - "[[Docker]]"
  - "[[Data Drift]]"
status: complete
---

# EPRM-Book Ch13: Planning for Operations

> [!abstract] In short
> **Operations** is everything involved in deploying, running and updating a system and its hardware in production. ML adds its own operational problems (keeping training and inference running, moving huge amounts of data, frequent updates because of experiments and drift), but Christian Kästner's main point is that operations is a **design concern**: a system built to be hard to scale, update and observe is an operations nightmare, so developers and data scientists should plan for it early. The chapter surveys the ideas operators work with: **service-level objectives**, **observability** (instrument, collect, analyse), **automated deployment** (CI/CD, canary releases), **containers and infrastructure as code**, **orchestration** (Kubernetes), **data engineering**, **incident response plans**, and the principles and tools gathered under **DevOps** and **MLOps**.
>
> Chosen as the chapter matching [[EPRM-L05 - Telemetry and CI-CD]], which covers the telemetry toolbox and CI/CD in more practical detail; not confirmed as an assigned week 5 reading.

The chapter's running example: a popular **blogging platform** hosting fifty thousand authors, with a **spam filter** backed by an in-house fine-tuned large language model of fifty billion parameters. It is built as microservices (showing a blog, editing posts, comments, user accounts, the spam filter), and Apache Kafka queues spam-filtering tasks to absorb load spikes. The organisation owns a few servers, only one of which has a GPU good enough for the model, and rents cloud resources when needed, which it has learned can get expensive fast.

## Operations is a design concern

Operating a system reliably at scale takes skill, preparation and infrastructure, and is often done by specialists: system administrators, release engineers, site reliability engineers, DevOps and MLOps engineers, data engineers. When a project reaches a certain scale, Kästner advises bringing such people in.

But operators can only run what developers give them. If observability is built into the infrastructure early and the software is packaged for easy deployment, operations goes smoothly, and operators can spend their time helping developers experiment faster instead of firefighting. So, in line with the book's "T-shaped" team members (deep in one field, literate in the neighbouring ones), data scientists and engineers should understand what operators need, and operators need some ML literacy to pick the right infrastructure. ML adds uncertainty and tools to operations but does not change its basic strategies.

## Service-level objectives

Start with requirements. A **service-level objective (SLO)** is a quality requirement for operating a system or component, usually stated as an average or distribution:

- maximum response latency ("99 percent of requests answered within 100 milliseconds");
- minimum throughput ("at least 5,000 requests per second");
- minimum availability, maximum error rate, time to deploy an update;
- for storage, durability; for big-data processing, throughput and job latency.

SLOs apply to the whole system and to each component separately, and a component can miss its SLO while the system as a whole meets its own. The blogging platform cares about the latency and availability of serving blogs and, separately, of the spam filter. Good error handling keeps the system up when a component fails: because spam-filter tasks sit in a queue, the platform keeps running while the filter is down and catches up later. Anticipating failure is what makes recovery possible.

SLOs are **negotiated** between operators and other stakeholders as trade-offs. Going from 99.9 to 99.99 percent availability cuts acceptable downtime from about nine hours to fifty-two minutes a year; for a blog's spam filter the infrastructure cost may outweigh the benefit, and even lower availability may be fine if it frees operators for more important work. Operations is **risk management**: deciding which risks are worth paying to reduce. When an SLO is written into a contract with penalties for missing it, it is a **service-level agreement (SLA)**, and SLAs can be part of a model inference service's interface documentation ([[EPRM-Book Ch10 - Deploying a Model]]).

## Observability

Operators need to see how the system is doing, which the chapter calls **observability**. Monitoring hardware (CPU, memory, uptime) works out of the box. Beyond that, a system should at least track its SLOs (the spam filter's response time, throughput and availability), and finer monitoring inside components finds bottlenecks: which components call the spam filter how often, and how much a slow filter slows them down.

Observing a system takes **three steps**:

1. **Instrumenting the system to produce telemetry.** In the simplest case, print statements writing to log files: the spam filter logs each analysed comment with its analysis time and spam score. Libraries such as **Prometheus** and **OpenTelemetry** (an open standard and toolkit for telemetry) record counters and distributions from the code: count requests and predicted spam, track inference latency as a distribution. Much infrastructure logs events by itself: web servers log every request, and remote-procedure-call libraries for microservices record which component calls which, how often, with what latency, so adopting one gives a lot of telemetry almost for free.
2. **Collecting telemetry** from many instances and places into one store. Prometheus pulls metrics from the systems it monitors (explained in [[EPRM-L05 - Telemetry and CI-CD]]); **statsd** is the opposite, **push** design: a server that systems send their metrics to. **Apache Flume** and **LogStash** collect and process logs at scale. The focus is moving large volumes efficiently and with low latency.
3. **Analysing telemetry**: extracting and aggregating measures (average response time from a server log) for dashboards and threshold alerts ([[EPRM-L05 - Telemetry and CI-CD]]), for example phoning a developer if the whole blog has been unreachable for more than three minutes. Specialised tools trace latency through networks of microservices.

On print statements the two sources differ: Kästner describes them as the simplest case of logging, while the lecture says never to use `print`, because a print has no level or timestamp and cannot be filtered or redirected by configuration ([[EPRM-L05 - Telemetry and CI-CD]]).

**Plan it early.** Modern telemetry systems are flexible, but deciding early what to observe makes analysis much simpler, and building on infrastructure that is observable out of the box is easy at the start and a large undertaking later. Early investment also builds a habit of data-driven decisions and catches problems in the first releases. Telemetry also serves more than operators: developers see what features are used, and telemetry can track business goals such as sign-ups and renewals. It is the basis for testing and experimenting in production ([[EPRM-Book Ch19 - Testing and Experimenting in Production]]). See [[ML Monitoring]].

## Automating deployments

Many organisations now release weekly or several times a day, which lets developers see features in production quickly and fix issues without waiting months. On the blogging platform, the spam-filter prompt will change often (new spam strategies) and the blog layout will be experimented with constantly, while the large model itself changes rarely.

Deployment is a core operator job and a frequent source of frustration; an urgent hotfix applied by hand, inconsistently or without testing, easily breaks the system. Automation removes manual steps, so it avoids mistakes, speeds up updates and makes rollback possible.

- **Continuous integration:** automatically build and test every change pushed to version control. A dedicated machine downloads the source after every change, runs the build scripts and all tests and other checks (such as static analysis), and reports problems. Each version must build on its own, not just on the developer's machine, and nobody can "forget" a dependency or skip the tests in a rush.
- **Continuous deployment:** once checks pass, deploy automatically. At its simplest a script uploads binaries or models to a server; usually it packages artifacts in a container, uploads it to a cloud service, launches new instances, adjusts network routing and shuts down the old ones. Artifacts are versioned so nothing still running or needed for a rollback is overwritten. Some organisations deploy every commit that passes.
- **Canary releases** roll a release out gradually and decide from telemetry whether to continue ([[EPRM-Book Ch19 - Testing and Experimenting in Production]]).

The lecture adds how this connects to branches and environments ([[EPRM-L05 - Telemetry and CI-CD]], [[CI-CD]]).

## Containers and infrastructure as code

The classic complaint: a release that worked on the developer's machine fails to install because of undocumented dependencies or configuration. With hundreds of machines it gets worse: every instance needs the same code, model and library versions, and the same accounts, permissions, network services and firewall settings. When the language model's API key changes, every spam-filter instance must get the new one at once, or some of them fail.

**Virtualisation.** Lightweight containers such as [[Docker]] moved the installation work to developers: they set up and test their code in a container, on a minimal fresh operating system, so missing dependencies show up immediately, and system configuration is set once in the container. The operator ships the container as one large artifact and focuses on hardware and networking. Every machine runs the same environment, the code is isolated from anything else on the machine, and **rolling back is switching to the previous container**. The cost is a small runtime overhead and some setup complexity. Infrastructure components (the MongoDB database, Kafka, the Grafana dashboard) are containerised too, often from ready-made images.

**Infrastructure as code.** Instead of logging into a machine and editing a configuration file, the operator writes a script that makes the change, so the setup can be repeated later and applied identically to many machines. Tools such as **Ansible** and **Puppet** provide ready-made steps. An excerpt of an Ansible playbook that installs Docker on every host:

```yaml
- hosts: all
  become: true            # run as administrator
  tasks:
    - name: Add Docker Repository
      apt_repository:
        repo: deb https://download.docker.com/linux/ubuntu bionic stable
        state: present
    - name: Update apt and install docker-ce
      apt: update_cache=yes name=docker-ce state=latest
```

The scripts and their configuration values are kept in version control like any code. With containers, such scripts now mostly set up the machines containers run on (installing the container runtime, configuring the network, installing hardware-monitoring tools), and less the applications themselves.

## Orchestration and scaling

Once everything runs in containers, someone still decides how many instances of each to run, on which hardware, and how to route requests. On the blogging platform, blog rendering runs anywhere, while the language model needs the one local GPU machine or rented GPU cloud capacity. Automating these decisions is **orchestration**.

**Kubernetes** is the best-known tool. Given containers and machines (local or cloud), it allocates containers to machines and starts or kills instances on operator commands or automatically based on load. It also restarts unresponsive containers, moves containers between machines, routes and balances requests, and manages container updates. When a blog post goes viral, Kubernetes can scale up the web servers without also scaling the spam filter. To decide when to scale, orchestration integrates with monitoring, and with cloud providers to buy and release machines. **Serverless** functions (code the cloud provider runs on demand, with no servers to manage) hand the whole scaling job to the provider. The same infrastructure allocates resources for large training jobs and scales inference services (Kubeflow is built on Kubernetes). Using ML to make these decisions is fashionable as **AIOps**.

Orchestration is complex and hard to learn (commercial cloud offerings hide much of it), so Kästner suggests most organisations wait until they really need many machines and frequent reallocation, while designing the architecture from the start so it **can** be scaled by adding machines.

## Data engineering in operations

ML systems move and store large amounts of training, inference and telemetry data, which stresses storage and processing. **Data engineers**, specialists in big-data systems and in moving data between systems, build pipelines and also keep them running. Tools exist for data quality and data monitoring, such as **Evidently** for drift detection and **Datafold** for data regression testing; they would catch a new wave of spam unlike anything in training, or a small change to data-cleaning code that silently discards 90 percent of the spam detector's test data. See [[Data Drift]].

## Incident response planning

Even well-designed systems fail eventually, and models will surprise you. An **incident response plan** prepares the response to bad events before they happen. For each class of problem you can anticipate:

- **Channels to report problems,** inside and outside the organisation, that reach someone who can act: a feedback button for missed spam or discriminatory filtering decisions, feeding a ticket system.
- **Experts on call:** someone with technical knowledge on call, and a list of who to contact for which part of the system (for a broken update, a suspected security breach, a safety concern).
- **Processes and infrastructure for anticipated problems:** a tool that scans dependencies for known vulnerabilities, with someone responsible for each report; a flag that switches spam filtering off without taking the whole platform down.
- **Recovery:** ways to roll back updates and restore backups, and to rerun the filter on recent comments after rolling back a bad model.
- **Telemetry collected in advance,** so the scope and origin of a problem can be diagnosed later: how long attackers have been getting spam past the filter, and what else they tried.
- **Investigation afterwards:** find the root cause, learn, and change things so the same incident cannot recur.
- **Public communication:** who speaks to the public, whether there is a status page, when lawyers or the CEO get involved.

Many of these rest on technical design: telemetry, versioning, fast and robust deployment pipelines. Automation speeds up the response, though faulty automation can also cause incidents.

## DevOps and MLOps principles

**DevOps** brings developers and operators together to run software better; **MLOps** is its newer variant for ML pipelines and model deployment (see [[MLOps]]). Neither has one agreed definition, but both share principles meant to reduce friction:

- **Look at the whole process and toolchain,** from creating to deploying to operating, and remove barriers between steps (containers between development and operations, data versioning inside ML pipelines).
- **Automate everything that can be automated,** from packaging and firewall configuration to drift detection and hyperparameter tuning: more reliable, more reproducible, faster.
- **Elastic infrastructure:** loosely coupled components that can be scaled independently.
- **Document, test and version everything:** scripts, configurations, data, transformations and models as well as code, with rapid rollback. Test model latency before deployment, and test the deployment scripts themselves.
- **Iterate and release frequently** in small increments for fast feedback: try several spam-detection prompts a day instead of one big monthly release.
- **Emphasise observability,** and decide from data, possibly automatically: roll back a model deployment if complaints about spam suddenly rise.
- **Shared goals and responsibilities** across developers, operators, data scientists and data engineers, for example making data scientists and operators jointly responsible for deploying models successfully and often.

An interview study of MLOps practitioners (Shankar et al., 2022) summarised their goals as **velocity** (fast iteration through automation), **validation** (automated testing and monitoring, quick feedback on models) and **versioning** (managing versions of models and data to recover from problems).

Two caveats. DevOps and MLOps are as much about changing culture toward collaboration as about tools, and the tools come second to the process. And they do not fit every project: they pay off most for web-deployed systems that evolve fast and experiment constantly, while autonomous trains or models shipped inside mobile apps need differently tailored infrastructure.

## The tooling market

A crowded, fast-moving market; the categories matter more than the names.

**DevOps:**

| Category | Examples |
|---|---|
| Communication | Jira, Trello, Slack, wikis |
| Version control | git, GitHub, Bitbucket |
| Build and test | make, maven, JUnit, Selenium, pip, Docker |
| CI/CD | Jenkins, TeamCity, CircleCI, GitHub Actions, Azure DevOps |
| Infrastructure as code | Ansible, Puppet, Chef, Terraform |
| Infrastructure as a service | AWS, Google Cloud, Azure, Heroku, OpenStack |
| Orchestration | Kubernetes, Docker Swarm, Apache Mesos |
| Logs | Logstash, Fluentd, Loki |
| Metrics | Prometheus, statsd, Graphite, InfluxDB |
| Dashboards | Grafana, Kibana |
| End-to-end observability | Datadog, New Relic, AppDynamics, Dynatrace |

**MLOps:**

| Category | Examples |
|---|---|
| Pipelines and workflows | Apache Airflow, Luigi, Kubeflow, Argo, DVC |
| Data versioning and catalogs | lakeFS, Delta Lake, DVC, DataHub |
| Data validation and drift | Great Expectations, TFDV, Alibi Detect |
| Scalable training, autoML | dask, Ray, hyperopt, NNI |
| Prompts and fine-tuning | LangChain, DSPy, Lakera Guard |
| Experiment tracking, model registry | MLflow, Neptune, Weights and Biases |
| Model serving | BentoML, TensorFlow Serving, Cortex |
| Model and data monitoring | Fiddler, Arize, Aporia |
| Feature stores | Feast, Tecton |
| Integrated platforms | SageMaker, Databricks, Azure ML |

The course stack sits in this map: [[Apache Airflow]] for pipelines, [[MLflow]] for experiments and models, Docker for packaging, Prometheus for metrics, GitHub Actions for CI/CD.

## What to be able to do

- Define operations and explain why it should be planned during system design.
- Define service-level objectives and agreements, give examples, and explain why they are negotiated trade-offs.
- Describe the three steps of observability, and pull (Prometheus) against push (statsd) collection.
- Explain continuous integration, continuous deployment and canary releases in Kästner's terms.
- Explain how containers and infrastructure as code make deployments consistent and rollback easy.
- Say what orchestration and Kubernetes do, and when to adopt them.
- List the parts of an incident response plan.
- Name the DevOps and MLOps principles and the velocity, validation and versioning goals.

## Flashcards

> [!card]- What does "operations" cover, per Kästner?
> All tasks, infrastructure and processes for deploying, running and updating a system in production.

> [!card]- Why should operations be considered during system design?
> A system hard to scale, update or observe is an operations nightmare.

> [!card]- What is a service-level objective?
> A quality requirement for operating a system, such as maximum latency or minimum availability.

> [!card]- Name typical service-level objectives.
> Maximum latency, minimum throughput, minimum availability, maximum error rate, time to deploy.

> [!card]- How does a service-level agreement differ from a service-level objective?
> An SLA is a contract with consequences or penalties if objectives are missed.

> [!card]- Roughly how much yearly downtime do 99.9 and 99.99 percent availability allow?
> About nine hours and about fifty-two minutes.

> [!card]- How can a system stay up when a component fails?
> Error handling, such as queueing work until the component recovers.

> [!card]- What are Kästner's three steps of observability?
> Instrument the system, collect the telemetry, analyse it.

> [!card]- What is a push design for telemetry collection?
> Systems send metrics to a collecting server, as with statsd.

> [!card]- Why can remote-procedure-call libraries give telemetry almost for free?
> They record which component calls which, how often and with what latency.

> [!card]- What is telemetry analysed into, per Kästner?
> Aggregated measures for dashboards and threshold alerts.

> [!card]- Why plan observability early?
> Infrastructure with built-in telemetry is easy to adopt at the start, hard to switch to later.

> [!card]- What does continuous integration guarantee about each version, per Kästner?
> It builds independently and passes all tests and checks, not just on the developer's machine.

> [!card]- Why are deployed artifacts versioned in continuous deployment?
> So nothing still running or needed for a rollback is overwritten.

> [!card]- How do containers make rollback easy?
> Rolling back means switching to the previous container.

> [!card]- What is infrastructure as code?
> Scripted, version-controlled configuration of machines, with tools like Ansible or Puppet.

> [!card]- With containers, what are infrastructure-as-code scripts mostly used for?
> Setting up the machines containers run on: runtime, network, monitoring tools.

> [!card]- What does Kubernetes do?
> Allocates containers to machines, scales, restarts, routes and updates them.

> [!card]- When does Kästner suggest adopting orchestration?
> When you really need many machines and frequent reallocation; design for scaling earlier.

> [!card]- What is AIOps?
> Using machine learning to automate operations decisions such as scaling.

> [!card]- Name the preparation parts of an incident response plan.
> Reporting channels, experts on call, processes for anticipated problems, recovery, telemetry collected in advance.

> [!card]- What does an incident response plan cover after an incident?
> Investigating the root cause, and public communication.

> [!card]- Why collect telemetry before an incident happens?
> To diagnose the scope and origin of a problem afterwards.

> [!card]- What is MLOps, relative to DevOps?
> The variant of DevOps focused on operating ML pipelines and deploying models.

> [!card]- Name five DevOps and MLOps principles.
> Whole-process view, automation, elastic infrastructure, versioning everything, frequent releases.

> [!card]- Besides automation and frequent releases, which two DevOps principles concern people and visibility?
> Emphasising observability, and shared goals and responsibilities.

> [!card]- What three goals did MLOps practitioners name in Shankar et al.'s interview study?
> Velocity, validation, versioning.

> [!card]- For which projects do DevOps and MLOps pay off most?
> Web-deployed systems that evolve fast and experiment constantly.

## Links

- **Course:** [[EPRM - Overview|Course overview]]
- **Lecture:** [[EPRM-L05 - Telemetry and CI-CD]] (logs, metrics, dashboards, alerts, what to monitor, CI/CD with GitFlow)
- **Next chapter used for this week:** [[EPRM-Book Ch19 - Testing and Experimenting in Production]]
- **Earlier readings by the same author:** [[EPRM-Book Ch10 - Deploying a Model]] · [[EPRM-Book Ch21 - Interdisciplinary Teams]] · [[EPRM-Book Ch22 - Technical Debt]]
- **Concepts:** [[ML Monitoring]] · [[CI-CD]] · [[Data Drift]] · [[Docker]] · [[MLOps]] · [[Apache Airflow]] · [[MLflow]]
- **Source:** Christian Kästner, *Machine Learning in Production: From Models to Products* (MIT Press), Chapter 13 "Planning for Operations", online edition, https://mlip-cmu.github.io/book/13-planning-for-operations.html (CC BY-NC-ND 4.0). The Ansible excerpt is the chapter's, shortened. Chosen as the chapter matching the week 5 lecture; the Canvas readings page was not checked.
- **Further (cited in the chapter):** Beyer et al., *Site Reliability Engineering* (O'Reilly, 2016), https://sre.google/; Kim et al., *The DevOps Handbook* (IT Revolution, 2021); Shankar et al., "Operationalizing Machine Learning: An Interview Study" (arXiv 2209.09125, 2022); Treveil et al., *Introducing MLOps* (O'Reilly, 2020); Lewis, Ozkaya and Xu, "Software Architecture Challenges for ML Systems" (ICSME 2021).
