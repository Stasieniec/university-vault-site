---
type: lecture
course: 5204EPRM6Y
week: 6
lecture: 6
date: 2026-12-02
book_sections: ["Kubernetes docs: Overview", "Kubernetes docs: Cluster Components", "Kubernetes docs: Pods"]
topics:
  - "[[Kubernetes]]"
  - "[[Containerization]]"
  - "[[Docker]]"
  - "[[ML Deployment Patterns]]"
  - "[[MLOps]]"
status: complete
---

# EPRM-L06: Kubernetes and Orchestration

> [!abstract] In short
> Production runs many containers on many machines: copies of the API, workflow stages that come and go, machines that fail, new versions to roll out. Who decides where each container runs and keeps them running? An **orchestrator**, and the standard one is **Kubernetes** (K8s). You tell Kubernetes the **desired state** ("three copies of this image, each with 1 GB of memory") and its control loops keep changing the **actual state** to match. That gives automated rollouts and rollbacks, bin packing and self-healing. A cluster has a **control plane** (API server, scheduler, controller manager, etcd) and **worker nodes** that run **pods**, the wrappers around containers that Kubernetes manages. You talk to it with **kubectl**, through a **context** (which cluster, as which user, in which namespace), and almost everything lives in a **namespace**.
>
> There is no written exam: this feeds Assignment 6 (Kubernetes and orchestration). The live-coding half of the lecture is not covered.

## From containers to orchestration

[[EPRM-L03 - Containerization and Software Engineering Processes|Week 3]] packaged code as [[Containerization|containers]]. Deployment went through three stages, each fixing the previous one's problem:

- **Traditional deployment:** apps run directly on one operating system on one physical machine. Nothing stops one app from taking all the resources, and every app shares the same installed libraries.
- **Virtualised deployment:** a **hypervisor** runs several **virtual machines** (VMs) on one machine, each with its own operating system, libraries and apps. Apps are isolated, but every VM carries a whole OS.
- **Container deployment:** a **container runtime** (the software that starts and stops containers) runs containers directly on the host's operating system. Each container holds only the app and its libraries, so containers are light and start fast.

Week 3 already named the next step: you build the image, push it to a registry, and **deploy it to an orchestrator**. On one laptop, [[Docker]] Compose is enough. Production is different. [[EPRM-L04 - Deployment Patterns|Week 4]]'s API has to be always up, so it runs as several copies on several machines; the batch DAG starts a container for every stage; [[EPRM-L05 - Telemetry and CI-CD|week 5]]'s continuous deployment ships new versions often. Someone has to decide which machine has room for which container, restart what crashes, move work off a dead machine and swap old versions for new ones without downtime. Doing that by hand does not scale, so a system does it.

> [!definition] Kubernetes
> An open-source platform for running containerised applications on a **cluster** (a group of machines, called **nodes**). You describe the desired state of your applications, and Kubernetes keeps the actual state matching it. The abbreviation **K8s** counts the eight letters between the K and the s.

## Desired state and the control loop

The idea behind everything Kubernetes does is a **control loop**, like a thermostat. You set the temperature you want (the desired state); the thermostat keeps measuring the room (the actual state) and switches the heating on or off to close the gap. It never "finishes": it keeps checking, because the actual state can change again at any moment.

Kubernetes works the same way. You do not say "start a container on machine 3". You say "there should be three running copies of `nova-api:1.4`". Components called **controllers** watch the cluster and, whenever actual and desired differ, act to close the gap. If a copy crashes, actual is two, desired is three, so a controller starts a new one. This style of describing *what* you want, and letting the system work out *how*, is called **declarative**.

Three capabilities follow from this loop.

**Automated rollouts and rollbacks.** Change the desired state from version 1.4 to 1.5 and Kubernetes moves the actual state there **at a controlled rate**: it creates new containers, removes old ones, and hands the resources of the old containers to the new ones. Users are served throughout. If the new version is bad, setting the desired state back to 1.4 is a rollback, done the same way.

**Automatic bin packing.** You give Kubernetes a cluster of nodes and tell it how much CPU and memory (RAM) each container needs. It fits the containers onto the nodes to make the best use of the resources, like fitting boxes of different sizes onto trucks so that each one fits and no truck is overloaded.

**Self-healing.** Kubernetes restarts containers that fail, replaces containers (for example when their node dies), kills containers that do not respond to your user-defined **health check**, and does not send clients to a container until it is ready to serve. Week 4's `/health` endpoint is exactly what such a health check calls.

Kubernetes also provides, more briefly:

- **Service discovery and load balancing:** a DNS name or IP address for a group of containers, with high traffic spread across them.
- **Storage orchestration:** mounting the storage you choose (local, cloud) into containers.
- **Secret and configuration management:** storing passwords, tokens and keys, and changing secrets and configuration without rebuilding images.

## The architecture

```mermaid
flowchart LR
  UI[UI]
  CLI["CLI: kubectl"]
  subgraph CP[Control plane]
    API[API server]
    SCH[Scheduler]
    CM[Controller manager]
    ETCD[(etcd)]
  end
  subgraph N1[Worker node 1]
    P1["Pod: 1 container"]
    P2["Pod: 2 containers"]
    RT1[Container runtime]
    K1[kubelet]
    KP1[kube-proxy]
  end
  subgraph N2[Worker node 2]
    P3["Pod: 3 containers"]
    P4["Pod: 1 container"]
    RT2[Container runtime]
    K2[kubelet]
    KP2[kube-proxy]
  end
  UI -.-> API
  CLI -.-> API
  CP --> N1
  CP --> N2
```

The **control plane** is the brain of the cluster. It decides; it does not run your applications.

- **API server:** the front door. Every request, from you, from the UI or from other components, goes through its HTTP API.
- **etcd:** a consistent, highly available key-value store holding all cluster data: the desired state and what is currently running. It is the cluster's memory.
- **Scheduler:** finds pods that have not been assigned to a node yet and picks a suitable node for each, based on what the pod needs and what each node has free. This is where bin packing happens.
- **Controller manager:** runs the controllers, the control loops that compare desired with actual state and act on the difference. Rollouts and self-healing happen here.

The **worker nodes** are the machines that run your applications. Each has:

- **Pods**, each holding one or more containers.
- A **container runtime**, which actually runs the containers (classically Docker).
- **kubelet:** an agent on each node that makes sure the pods assigned to that node are running, with their containers.
- **kube-proxy:** maintains the network rules on the node so traffic sent to a group of pods reaches one of them.

People reach the cluster through a **user interface**: a web dashboard (UI) or the command line, **kubectl**. Both talk to the API server.

> [!example] What happens when you ask for three copies of the API
> 1. You send "three copies of `nova-api:1.4`, each needing 1 GB of memory" with kubectl. The API server stores it in etcd.
> 2. A controller sees that zero copies exist and three are wanted, so it asks the API server to create three pods (in practice through a Deployment and its ReplicaSet, at the end of this note).
> 3. The scheduler sees three pods with no node and assigns each to a node with enough free memory.
> 4. On each chosen node, the kubelet sees a pod assigned to it and tells the container runtime to start the container.
> 5. Later node 2 dies. After a timeout its pod is marked gone, so actual is two, desired is three, so the controller creates a replacement and the scheduler places it on a healthy node.

From outside the course material: Kubernetes has since dropped its built-in Docker support, and most clusters now use runtimes such as containerd. Images built with Docker run unchanged.

## Pods

> [!definition] Pod
> The smallest unit Kubernetes creates and manages: a group of one or more containers that share network and storage and are always placed on the same node together. In the **one-container-per-pod** model, the most common use, a pod is a wrapper around a single container. **Kubernetes manages pods rather than managing the containers directly.**

Why a wrapper at all? Sometimes containers belong together: they must run on the same machine, start and stop together and share a network. A pod expresses that, and Kubernetes schedules, restarts and replaces it as one unit. From the Kubernetes documentation: an example is a web server plus a sidecar container that refreshes the files it serves. With one container per pod, the pod adds what Kubernetes needs around it: its node, its status and (per the documentation) its own IP address.

Pods are where your apps or workflow stages run. Week 4's API becomes a set of identical pods, and each stage of a batch DAG can run as a pod that starts, does its work and exits. From outside the course material: Airflow can run tasks this way with its `KubernetesPodOperator`, the Kubernetes counterpart of the `DockerOperator` in week 4's DAG.

Pods are disposable. A dead pod is not repaired; a controller creates a new one, possibly on another node (and, per the Kubernetes documentation, with a new IP address). So you normally ask for pods through a higher-level object (a Deployment, at the end of this note) instead of creating them by hand.

## kubectl, contexts and namespaces

**kubectl** is the command-line interface to a Kubernetes cluster (on macOS, `brew install kubectl`). In practice it is used mostly to see the status of the cluster and to debug applications running on it.

A company often has several clusters (say acceptance and production), with different access in each. kubectl keeps these apart with **contexts**.

> [!definition] Context, cluster, namespace, user
> - **Cluster:** a set of nodes run by one control plane.
> - **Namespace:** a named group of resources inside a cluster, isolating and organising them. (Almost) everything you do, you do in a namespace.
> - **User:** the identity you act as, which decides what you are allowed to do.
> - **Context:** a named combination of cluster, namespace and user. A context groups access: switching context switches all three at once.

The course pictures a context as nested: a cluster, a namespace in it, and the user you act as there.

From the Kubernetes documentation (outside the course material): contexts are stored in a **kubeconfig** file, by default `~/.kube/config`, and kubectl uses the **current context** unless told otherwise.

**Namespaces** split one cluster into separate spaces, for example one per team, project or environment. From the Kubernetes documentation: resource names only need to be unique within a namespace, so two teams can both have a pod called `api`. Namespaces also carry access control, through a chain: **users** sign in through the cloud provider's **IAM role** (identity and access management, the cloud's own permission system), the IAM role is mapped to a **Kubernetes user**, and an **RBAC role** (role-based access control) says what that user may do. So access can be granted per namespace: you can deploy in your team's namespace and not touch the others. From outside the course material: a new cluster has a `default` namespace, used when you name none.

The navigation commands:

```bash
kubectl config get-contexts                     # list available contexts
kubectl config use-context context_name         # switch to a context
kubectl config current-context                  # which context am I on?
kubectl get namespace                           # list namespaces in this cluster
kubectl config set-context context_name --namespace=namespace_name
                                                # make a namespace the default for a context
```

The last command changes which namespace a context points to, so later commands in that context go to that namespace without naming it each time.

## Outside the course material: the objects you meet next

The objects that turn the ideas above into something you can run:

- **Deployment:** describes the desired state of a stateless app: which image, how many copies (**replicas**), which labels. It is the usual way to run something like week 4's API. Changing its image starts a **rolling update**: a new set of pods is scaled up while the old one is scaled down; by default it never goes far below or above the desired count.
- **ReplicaSet:** an object created by the Deployment that states how many identical pods should run; when one dies, the ReplicaSet controller creates a replacement. You rarely touch it directly.
- **Service:** a stable name and IP address in front of a changing set of pods, chosen by their labels, with traffic spread across them. Pods come and go with new addresses; the Service stays. Inside the cluster it is reachable by its name, much like a Compose service name.

A minimal Deployment, written as a YAML **manifest**:

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: nginx-deployment
spec:
  replicas: 3                  # desired state: three pods
  selector:
    matchLabels:
      app: nginx               # which pods this Deployment owns
  template:                    # the pod to create, three times
    metadata:
      labels:
        app: nginx
    spec:
      containers:
      - name: nginx
        image: nginx:1.14.2
        ports:
        - containerPort: 80
```

```bash
kubectl apply -f deployment.yaml                     # send the desired state to the cluster
kubectl get pods                                     # list pods and their status
kubectl describe pod <pod-name>                      # details and recent events (why it fails to start)
kubectl logs <pod-name>                              # the container's stdout and stderr
kubectl rollout status deployment/nginx-deployment   # follow a rolling update
kubectl rollout undo deployment/nginx-deployment     # roll back to the previous version
```

`kubectl apply` is declarative: running it again with an edited file changes the desired state, and the controllers do the rest. `logs` is the Kubernetes version of week 3's `docker logs`; `describe` is like `docker inspect` for a running container, plus recent events.

## What to be able to do

- Explain why many containers on many machines need an orchestrator, and describe traditional, virtualised and container deployment.
- Explain desired state, actual state and the control loop, and how rollouts, rollbacks and self-healing follow from it.
- Explain automatic bin packing and what you must tell Kubernetes for it to work.
- Name the control plane components and the node components and say what each does.
- Define a pod and explain why Kubernetes manages pods instead of containers.
- Tell a cluster, a context, a namespace and a user apart, and describe the access chain from IAM role to RBAC role.
- Use the kubectl navigation commands.

## Exam questions

> [!exam]- Your fraud API runs as containers on three servers, started by hand with Docker. Why would you move it to Kubernetes? Name the capabilities that help.
> **Key points:** manual placement, restarts and upgrades do not scale; desired state, kept by control loops; automated rollouts and rollbacks at a controlled rate; bin packing from stated CPU and memory needs; self-healing: restart, replace, kill on failed health check, no traffic until ready.
>
> With containers started by hand, a person decides which server runs which copy, notices crashes, restarts containers, moves work off a dead server and upgrades each copy without taking the API down. That does not scale as the number of containers, machines and deployments grows. Kubernetes replaces this with a declared desired state, such as three copies of the API image each needing a given amount of memory, and control loops that keep changing the actual state to match it. Automated rollouts and rollbacks move the running copies from one version to another at a controlled rate, creating new containers and removing old ones, and a rollback is the same move back. Automatic bin packing places containers on the cluster's nodes according to the CPU and memory each needs, so nobody plans servers by hand. Self-healing restarts failed containers, replaces them when a node dies, kills containers that fail their health check (such as a `/health` endpoint) and does not send them traffic until they are ready. Kubernetes also gives the copies a DNS name or IP address and spreads traffic across them, and manages secrets and configuration without rebuilding images.

> [!exam]- Describe the components of a Kubernetes cluster and what each does. Use the example of a pod whose node dies.
> **Key points:** control plane: API server (front door), etcd (stores cluster state), scheduler (assigns pods to nodes), controller manager (control loops); worker node: pods, container runtime, kubelet, kube-proxy; users reach the API server through kubectl or a UI; node dies: controller sees fewer pods than desired, creates a new pod, scheduler places it, kubelet starts it.
>
> The control plane decides and the worker nodes run the work. The API server is the entry point: kubectl, the UI and the other components all go through its API. etcd is a key-value store holding all cluster data, both the desired state and what is running. The scheduler assigns each new pod to a node with enough free resources. The controller manager runs controllers, loops that compare desired and actual state and act on the difference. Each worker node runs pods, a container runtime that actually starts the containers, a kubelet agent that makes sure the pods assigned to its node are running, and kube-proxy, which maintains the network rules that route traffic to pods. When a node dies, after a timeout its pods are marked gone, so a controller sees fewer running pods than desired and asks the API server for a new one; the scheduler places it on a healthy node and that node's kubelet has the runtime start the container.

> [!exam]- What is a pod, and why does Kubernetes manage pods instead of containers directly?
> **Key points:** smallest unit Kubernetes creates and manages; one or more containers sharing network and storage, always on the same node; one-container-per-pod is the common case, pod as wrapper; containers that belong together are scheduled, started and replaced as one unit; pods are disposable, replaced by controllers.
>
> A pod is the smallest unit Kubernetes creates and manages: a group of one or more containers that share network and storage and are always placed on the same node together. In the most common case it holds a single container, and the pod is a wrapper that adds what Kubernetes needs around it: which node it runs on, its status and its own IP address. Managing pods lets Kubernetes treat containers that belong together, which must share a machine and a network and start and stop together, as one unit that is scheduled, started, restarted and replaced together. Pods are where apps and workflow stages run, and they are disposable: when one dies a controller creates a new one, possibly on another node, so pods are usually requested through higher-level objects instead of created by hand.

> [!exam]- Explain the difference between a cluster, a namespace and a context, and how access to a namespace is granted. Then show how you would switch to working in the namespace `team-a` of the acceptance cluster.
> **Key points:** cluster: nodes run by one control plane; namespace: isolated, organised group of resources inside a cluster, almost everything happens in one; context: named combination of cluster, namespace and user, groups access; access: IAM role, mapped to a Kubernetes user, given an RBAC role; get-contexts, use-context, get namespace, set-context with --namespace.
>
> A cluster is a set of machines run by one control plane. A namespace divides a cluster into isolated groups of resources, so access can be granted per namespace; almost everything you do in Kubernetes happens inside a namespace. A context is kubectl's named combination of a cluster, a namespace and the user you act as there, so it groups your access: switching context changes all three. Access itself runs from the cloud's IAM role, mapped to a Kubernetes user, whose RBAC role says what it may do. To work in `team-a` on acceptance, list the contexts with `kubectl config get-contexts`, switch with `kubectl config use-context <acceptance-context>`, check with `kubectl config current-context`, list namespaces with `kubectl get namespace`, and make `team-a` the default with `kubectl config set-context <acceptance-context> --namespace=team-a`.

## Flashcards

> [!card]- Why does production need an orchestrator instead of Docker Compose?
> Many copies on many machines: placement, restarts and upgrades by hand do not scale.

> [!card]- What problem of traditional deployment did virtual machines solve?
> No resource boundaries or isolation between apps on one machine; all apps share one set of libraries.

> [!card]- How does container deployment improve on virtualised deployment?
> Containers share the host OS instead of each carrying a whole OS.

> [!card]- What do you give Kubernetes instead of step-by-step instructions?
> The desired state of your applications.

> [!card]- What is the declarative style of managing applications?
> Describing what you want and letting the system work out how.

> [!card]- What is a control loop in Kubernetes?
> A controller repeatedly comparing actual with desired state and acting on the difference.

> [!card]- Why does a Kubernetes control loop never finish?
> Actual state can drift from desired at any moment, so it keeps checking.

> [!card]- How does a Kubernetes rollout change versions?
> At a controlled rate: new containers created, old ones removed.

> [!card]- How does Kubernetes roll back a bad version?
> The desired state is set back to the old version and reached the same way.

> [!card]- What must you tell Kubernetes for automatic bin packing?
> How much CPU and memory each container needs.

> [!card]- Name four things Kubernetes self-healing does.
> Restarts failed containers; replaces containers (e.g. when their node dies); kills those failing health checks; withholds traffic until ready.

> [!card]- What are the four control plane components?
> API server, scheduler, controller manager, etcd.

> [!card]- What does the Kubernetes API server do?
> It is the entry point every request and component goes through.

> [!card]- Which Kubernetes component stores all cluster data, desired state and what is running?
> etcd.

> [!card]- Which control plane component assigns unscheduled pods to nodes?
> The scheduler.

> [!card]- What does the controller manager run?
> The controllers: control loops that drive actual state to desired state.

> [!card]- What does the kubelet do?
> Makes sure the pods assigned to its node are running.

> [!card]- How does the Kubernetes scheduler differ from the kubelet?
> The scheduler picks a node for a pod; the kubelet makes it run there.

> [!card]- What does kube-proxy do?
> Maintains network rules on a node so traffic reaches pods.

> [!card]- Which component on a worker node actually runs the containers?
> The container runtime.

> [!card]- What is a pod?
> The smallest unit Kubernetes manages: one or more containers sharing network and storage.

> [!card]- Why group containers in one pod?
> Containers that belong together get scheduled, started and replaced as one unit on one node.

> [!card]- Why are pods usually created through a higher-level object?
> Pods are disposable: a controller has to replace dead ones.

> [!card]- What is kubectl mostly used for?
> Seeing the status of the cluster and debugging applications on it.

> [!card]- Which three things does a Kubernetes context combine?
> Cluster, namespace and user.

> [!card]- How does a Kubernetes namespace differ from a context?
> A namespace groups resources in a cluster; a context picks cluster, namespace and user for kubectl.

> [!card]- What are Kubernetes namespaces for?
> Isolating and organising resources inside one cluster.

> [!card]- How does a cloud user get permissions in a Kubernetes namespace?
> IAM role, mapped to a Kubernetes user, given an RBAC role.

> [!card]- Which kubectl command switches to another context?
> `kubectl config use-context context_name`

> [!card]- Which kubectl command sets the namespace a context uses?
> `kubectl config set-context context_name --namespace=namespace_name`

## Links

- **Course:** [[EPRM - Overview|Course overview]]
- **Previous lecture:** [[EPRM-L05 - Telemetry and CI-CD]] (continuous deployment, which deploys to clusters like this one)
- **Earlier material this builds on:** [[EPRM-L03 - Containerization and Software Engineering Processes]] (containers, images, registries, orchestrators, Docker Compose) · [[EPRM-L04 - Deployment Patterns]] (the always-on API, the batch DAG with one container per task, `/health`)
- **Concepts:** [[Kubernetes]] · [[Containerization]] · [[Docker]] · [[ML Deployment Patterns]] · [[Apache Airflow]] · [[CI-CD]] · [[Development, Acceptance and Production Environments]] · [[MLOps]]
- **Source:** lecture slides, "Kubernetes and Orchestration", Kemal T. Yesilbek, 2 December 2026. Its descriptions of what Kubernetes provides and of the one-container-per-pod model are taken from the Kubernetes documentation. Live coding: `kemalty/uva-mlprod-code`, `deploying-ml-systems/1-orchestration`.
- **Kubernetes documentation (used for the lecture's definitions and for the additions marked as from outside the course):** Overview, https://kubernetes.io/docs/concepts/overview/; Cluster components, https://kubernetes.io/docs/concepts/overview/components/; Controllers, https://kubernetes.io/docs/concepts/architecture/controller/; Pods, https://kubernetes.io/docs/concepts/workloads/pods/; Namespaces, https://kubernetes.io/docs/concepts/overview/working-with-objects/namespaces/; kubeconfig and contexts, https://kubernetes.io/docs/concepts/configuration/organize-cluster-access-kubeconfig/; Deployments, https://kubernetes.io/docs/concepts/workloads/controllers/deployment/; Services, https://kubernetes.io/docs/concepts/services-networking/service/.
