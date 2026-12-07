---
type: concept
aliases: [K8s, container orchestrator]
course: [EPRM]
tags: [mlops, deployment, tools]
status: complete
---

# Kubernetes

## Definition

> [!definition] Kubernetes
> **Kubernetes** (K8s) is an open-source platform for running [[Containerization|containerised]] applications on a **cluster** of machines (**nodes**). You declare the **desired state** of your applications (which image, how many copies, how much CPU and memory), and control loops keep changing the **actual state** to match it. It is the most widely used container **orchestrator**.

## Intuition

> [!intuition] A thermostat for your containers
> A thermostat does not run a heating schedule you wrote; you set a temperature and it keeps switching the heating to reach it. Kubernetes works the same way: you say "three copies of the API should run", and its controllers keep checking and act whenever reality differs, starting a copy when one crashes or its machine dies.

## How it works

- **Control plane** (decides): the **API server** is the entry point for every request; **etcd** stores all cluster data; the **scheduler** assigns new pods to nodes with enough free resources; the **controller manager** runs the control loops.
- **Worker nodes** (run the work): **pods**, a **container runtime** that runs the containers, the **kubelet** agent that makes sure the node's pods are running, and **kube-proxy**, which maintains the network rules that route traffic to pods.
- **Pod:** the smallest unit Kubernetes manages, one or more containers sharing network and storage on one node. Usually one container per pod; Kubernetes manages pods, not containers directly.
- **kubectl:** the command-line interface. A **context** combines a cluster, a namespace and a user; a **namespace** isolates and organises resources inside a cluster, and access to it runs from a cloud IAM role, through a Kubernetes user, to an RBAC role.

## Key Properties / Variants

- **Automated rollouts and rollbacks:** a new version replaces the old one at a controlled rate; a rollback is the same move back.
- **Automatic bin packing:** containers are placed on nodes according to the CPU and memory they declare.
- **Self-healing:** failed containers are restarted or replaced, containers failing their health check are killed, and none gets traffic before it is ready.
- Also service discovery and load balancing, storage orchestration, and secret and configuration management.
- Everyday objects (Kubernetes documentation, outside the EPRM lecture): a **Deployment** declares an app's replicas and image and performs rolling updates through a **ReplicaSet**; a **Service** gives a changing set of pods one stable name and address. Manifests are YAML, sent with `kubectl apply -f`.

## Connections

- Runs: [[Containerization|containers]] built with [[Docker]]
- Hosts the always-on APIs and batch stages of: [[ML Deployment Patterns]] (a stage can run as a pod, e.g. from [[Apache Airflow]])
- Deployed to by: [[CI-CD]]
- Health checks use endpoints like those in: [[HTTP API]]
- Part of: [[MLOps]]

## Appears In

- [[EPRM-L06 - Kubernetes and Orchestration]]
