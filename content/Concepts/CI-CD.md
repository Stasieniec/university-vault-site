---
type: concept
aliases: ["CI/CD", continuous integration, continuous deployment, continuous delivery, CI pipeline, CD pipeline, GitHub Actions]
course: [EPRM]
tags: [software-engineering, process, mlops, deployment]
status: complete
---

# CI-CD

## Definition

> [!definition] CI/CD
> **Continuous integration (CI)** automatically checks every change before it is merged into a long-living branch: does it conflict with the existing code, and does it pass the quality checks (tests, build, formatting, security)? A change that fails CI is rejected.
> **Continuous deployment (CD)** automatically deploys code whenever it is merged into a long-living branch that targets an environment, with passing CI as a prerequisite. Nobody deploys by hand.

## Intuition

> [!intuition] From release day to release as you code
> On an old-style release day, weeks of everyone's changes met at once, a person checked quality by hand and another followed a list of steps to deploy. Conflicts and bugs all surfaced together. CI/CD shrinks each change and puts a machine in charge of checking and shipping it, so releasing becomes routine and a mistake affects one small change.

## How it works

```mermaid
flowchart LR
  F[feature branch] -->|pull request| C1{CI}
  C1 -->|fail| X[rejected]
  C1 -->|pass and approved| DV[develop]
  DV -->|CD| ACC[Acceptance]
  DV -->|cut| RB[release branch]
  RB -->|pull request| C2{CI}
  C2 -->|pass and approved| M[main]
  M -->|CD| PRD[Production]
```

**A typical CI pipeline:** run the full test suite ([[Unit Testing|unit]] and [[Integration Testing|integration tests]]), build the [[Docker]] image or package, check formatting, run security checks (such as vulnerable dependencies), and any other standards the team agreed on.

**A typical CD pipeline:** build the Docker image and deploy it to the target environment. In more detail (Kästner): upload the versioned container to a cloud service, start new instances, switch network routing to them, shut down the old ones. Keeping every version makes rollback a switch back to the previous image.

**Where it runs:** pipelines are scripts that someone has to write and some machine has to run. The EPRM course uses **GitHub Actions**: workflows are YAML files in `.github/workflows/`, triggered by events such as a pull request or a push to a branch, with jobs running on fresh virtual machines (runners). Other CI/CD services include Jenkins and CircleCI (named by Kästner).

**Enforcement** (GitHub documentation, outside the course): the "rejected if CI fails" rule is a branch protection setting; a protected branch can be configured to require passing checks and an approved review before merging.

A hotfix branch cut from main goes through the same CI, and its merge into main deploys to production.

## Key Properties / Variants

- **Continuous delivery** (the other meaning of CD, outside the EPRM slides): every change that passes CI is kept ready to deploy, but a person triggers the production deployment.
- **Builds on a clean machine:** CI downloads the code fresh, so a missing dependency or a skipped test cannot slip through.
- **Paired with telemetry:** frequent automatic deployments are safe only if monitoring shows the effect of each one; canary releases automate this pairing.
- **For ML** (a general point, outside the course): besides code, pipelines can build and test the training and serving images.

## Connections

- Maps branches to environments via: [[GitFlow]] · [[Development, Acceptance and Production Environments]]
- Runs: [[Unit Testing]] · [[Integration Testing]]
- Builds and ships: [[Docker]] images
- Part of: [[MLOps]]
- Made safe by: [[ML Monitoring]]

## Appears In

- [[EPRM-L05 - Telemetry and CI-CD]]
- [[EPRM-Book Ch13 - Planning for Operations]]
- [[EPRM-Book Ch19 - Testing and Experimenting in Production]]
