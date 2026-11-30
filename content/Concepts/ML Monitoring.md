---
type: concept
aliases: [ML monitoring, model monitoring, telemetry, observability, system monitoring, data monitoring, business monitoring, alert fatigue]
course: [EPRM]
tags: [mlops, monitoring, production]
status: complete
---

# ML Monitoring

## Definition

> [!definition] ML monitoring
> **Monitoring** an ML system means collecting **telemetry** (data the running system produces about itself) and watching it so that problems are found **proactively**: errors and abnormal activity are captured and engineers alerted immediately, before users notice. In the EPRM course the toolbox is **logs, metrics, dashboards and alerts**, applied to three layers: **system**, **data** and **business**. Kästner calls the broader property **observability**.

## Intuition

> [!intuition] Deploy and forget, until an alert comes in
> A team cannot watch every system it has shipped, but it also cannot assume "no complaints means no problem", because an ML model can degrade without crashing. Monitoring turns the system into one that reports its own health, so engineers can move on to new work and get called back only when something needs them.

## The toolbox

| Tool | What it is | Collected by |
|---|---|---|
| **Logs** | text per operation, with a level (DEBUG, INFO, WARNING, ERROR, CRITICAL) | log aggregator |
| **Metrics** | numbers: counters, gauges, histograms | time-series database (e.g. Prometheus) |
| **Dashboards** | visualised metrics; status at a glance | dashboarding tool (e.g. Grafana) |
| **Alerts** | notifications of potential issues, by severity | alert manager (e.g. Alertmanager) |

**Metric types** (Prometheus):
- **Counter:** only increases; read as a rate (requests per second).
- **Gauge:** goes up and down; read as the current value (CPU, memory, a drift score).
- **Histogram:** values in bins; keeps the distribution, so percentiles can be read (latency, predicted probabilities).

A common way to turn a counter or histogram into a number on a dashboard is a sliding-window query, such as the average over the last five minutes.

## What to monitor

| Layer | Covers | Examples |
|---|---|---|
| **System** | infrastructure and general system, no data logic | CPU, memory, latency, request count, error codes, uptime, model version |
| **Data** | input and output data, mainly drift | row count, cardinality, distributions, quality checks, feature shift, output shift |
| **Business** | whether the system achieves its purpose | KPIs, predictive performance, A/B test results |

Silent errors live in the data layer, which is why drift detection is the ML-specific part. Predictive performance needs labels from production; ways to get them (wait and see, labelling samples, asking or watching users, shadow execution) are in Kästner's Chapter 19.

## Key Properties

- **Scales with criticality:** a low-impact pipeline may need only basic system and drift monitoring; a mission-critical system needs everything in detail, an incident response plan and a 24-hour on-call rota.
- **Alert fatigue:** too many alerts get ignored, too few miss issues. Alerts differ in severity (warning, critical) and some are false positives.
- **Pull or push collection:** Prometheus pulls metrics from services; short-lived jobs push to a Pushgateway; statsd is a push design.
- **Plan it early:** Kästner argues observability is cheaper to build in from the start, by choosing infrastructure that emits telemetry out of the box.
- **Telemetry is not free:** volume strains storage and networks (sample, or keep only extracted features), and logs can hold personal data.
- **Basis for experiments:** A/B tests and canary releases are experiments in production that build on telemetry.

## Connections

- Watches for: [[Data Drift]]
- Part of the operate and monitor stage of: [[MLOps]]
- Makes frequent deployment safe with: [[CI-CD]]
- Monitors services deployed via: [[ML Deployment Patterns]] · [[HTTP API]]

## Appears In

- [[EPRM-L05 - Telemetry and CI-CD]]
- [[EPRM-Book Ch13 - Planning for Operations]]
- [[EPRM-Book Ch19 - Testing and Experimenting in Production]]
