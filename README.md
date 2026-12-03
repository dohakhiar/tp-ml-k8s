# TP Kubernetes — ML stack "Breast Cancer" on Minikube

A complete ML application deployed on Kubernetes:
a **Job** trains two models → **MinIO** stores them → a **FastAPI** API serves them →
**Redis** counts and caches predictions → a **Streamlit** UI displays everything,
all behind a single **Ingress** at `http://bc.local`.

```
 Browser / curl ──► Ingress bc-ingress (nginx, host bc.local)
                        │  /api/...                 │  / (everything else)
                        ▼                           ▼
              Service bc-api:8000          Service bc-front:80 ──► Pod Streamlit :8501
              Deployment bc-api (3 Pods,           │  calls http://bc-api:8000 (internal DNS)
              HPA 2→6)  ◄──────────────────────────┘
                 │  loads models                │ counts / caches
                 ▼                              ▼
         Service minio:9000              Service base:6379
         Deployment minio (emptyDir)     Deployment redis
                 ▲
                 │ uploads models/v1/*, models/v2/*
         Job bc-train-v1 / bc-train-v2

  Config injected into Pods: ConfigMaps ml-config + model-config, Secrets minio-secret + api-secret
```

---

## 1. Folder layout

```
tp-ml-k8s/
├── app/                        application code + Dockerfiles
│   ├── trainer/  train.py      trains LogisticRegression/LinearRegression (linear) or RandomForest (forest)
│   ├── api/      main.py       FastAPI: /health /ready /api/info /api/stats /api/predict/* /api/admin/break-health
│   └── front/    app.py        Streamlit UI
├── config/model-config.yaml    the file turned into ConfigMap model-config (threshold_malin)
├── k8s/                        ALL manifests, final state (end of part B)  ← what you hand in
│   ├── 00-pod-api.yaml         lone Pod (to show its limits)
│   ├── 01-secrets.yaml         minio-secret, api-secret
│   ├── 02-configmaps.yaml      ml-config (env vars), model-config (file)
│   ├── 03-minio.yaml           Deployment + Service minio
│   ├── 04-train-job-v1.yaml    Job bc-train-v1 (linear)
│   ├── 05-redis.yaml           Deployment redis + Service "base"
│   ├── 06-api.yaml             Deployment + Service bc-api (v1)
│   ├── 07-front.yaml           Deployment + Service bc-front
│   ├── 08-ingress.yaml         Ingress bc-ingress
│   ├── 09-hpa.yaml             HPA bc-api 2→6 @ 50 % CPU
│   ├── 10-load-generator.yaml  load generator to make the HPA scale
│   ├── 11-train-job-v2.yaml    Job bc-train-v2 (forest)
│   └── 12-api-v2.yaml          Deployment bc-api v2 (bc-api:2.0 + models v2)
├── k8s-partie-A/               snapshot of the manifests at the end of part A (no probes/resources)
├── scripts/                    build.ps1/.sh, test-api.ps1/.sh, watch-api.ps1/.sh, cleanup.ps1,
│                               smoke-test.sh (strict API test used by the CI)
├── .github/workflows/
│   ├── ci.yml                  CI: throw-away Minikube on a GitHub runner, whole stack + smoke test
│   └── cd.yml                  CD: self-hosted runner on the TP PC, rolling update + auto-rollback
└── docs/COMPTE_RENDU.md        answers Q1→Q24 (French, ready to paste into your PDF)
```

> ⚠️ **Never run `kubectl apply -f k8s/` on the whole folder.** `06-api.yaml` and `12-api-v2.yaml`
> define the *same* Deployment (the last one applied wins → you'd get v2), `00-pod-api.yaml` recreates the
> lone Pod and `10-load-generator.yaml` starts the load. Apply files one by one, in the order below.

---

## 2. Prerequisites

Docker Desktop, Minikube, kubectl. All commands are run **from the project root** (`tp-ml-k8s/`).
Commands are written for **PowerShell** (the TP environment); Linux/macOS differences are noted.

---

## 3. Commands — step by step

### 3.0 Environment

```powershell
minikube start
minikube addons enable ingress
minikube addons enable metrics-server
kubectl get nodes                                  # STATUS Ready

.\scripts\build.ps1                                # Linux/macOS: ./scripts/build.sh
minikube image ls | findstr bc-                    # Linux/macOS: | grep bc-
# expected: bc-trainer:1.0, bc-api:1.0, bc-api:2.0, bc-front:1.0
```

If PowerShell refuses the script: `Set-ExecutionPolicy -Scope Process Bypass`.

### PART A — Deploy the stack

#### A1. A lone Pod and its limits (Q3, Q4)
```powershell
kubectl apply -f k8s/00-pod-api.yaml
kubectl get pods -o wide                           # 1/1 Running...
kubectl logs bc-api-pod                            # ...but "Failed to resolve 'minio'" -> no models
kubectl delete pod bc-api-pod
kubectl get pods                                   # it does NOT come back
```

#### A2. Secrets and ConfigMaps (Q5, Q6)
How the files were generated (GMA — *Generate*). The real values are only in `k8s/01-secrets.yaml`,
which stays on your PC (it is in `.gitignore`); replace the `<...>` placeholders with them:
```powershell
kubectl create secret generic minio-secret --from-literal=MINIO_ACCESS_KEY=<MINIO_ACCESS_KEY> `
  --from-literal='MINIO_SECRET_KEY=<MINIO_SECRET_KEY>' --dry-run=client -o yaml
kubectl create secret generic api-secret --from-literal=API_KEY=<API_KEY> --dry-run=client -o yaml
kubectl create configmap model-config --from-file=config/model-config.yaml --dry-run=client -o yaml
```
*Apply* and inspect:
```powershell
kubectl apply -f k8s/01-secrets.yaml
kubectl apply -f k8s/02-configmaps.yaml
kubectl get cm,secret
kubectl describe cm ml-config
kubectl get secret minio-secret -o yaml
# decode MINIO_SECRET_KEY
[Text.Encoding]::UTF8.GetString([Convert]::FromBase64String((kubectl get secret minio-secret -o jsonpath="{.data.MINIO_SECRET_KEY}")))
# Linux/macOS: kubectl get secret minio-secret -o jsonpath="{.data.MINIO_SECRET_KEY}" | base64 -d
```

#### A3. MinIO (Q7, Q8)
```powershell
kubectl apply -f k8s/03-minio.yaml
kubectl get pods -l app=minio -w                   # wait for 1/1 Running, Ctrl+C
kubectl port-forward svc/minio 9001:9001           # leave running, open http://localhost:9001
# login: the MINIO_ACCESS_KEY / MINIO_SECRET_KEY of minio-secret   -> no bucket yet
```

#### A4. Training Job v1 (Q9, Q10)
```powershell
kubectl apply -f k8s/04-train-job-v1.yaml
kubectl get jobs -w                                # COMPLETIONS 1/1, Ctrl+C
kubectl get pods -l job-name=bc-train-v1           # STATUS Completed
kubectl logs job/bc-train-v1                       # accuracy / F1 / R2 / MAE
```
Expected logs (you should get the same numbers — fixed random seed):
```
Classification : accuracy=0.9825  F1(maligne)=0.9762
Regression     : R2=0.9958  MAE=13.89
```
In the MinIO console: bucket `models/v1/` contains `classifier.joblib`, `regressor.joblib`, `metrics.json`.

Re-apply test for Q10: `kubectl apply -f k8s/04-train-job-v1.yaml` → `job.batch/bc-train-v1 unchanged`.

#### A5. Redis, the "base" (Q11)
```powershell
kubectl apply -f k8s/05-redis.yaml
kubectl exec deploy/redis -- redis-cli ping        # PONG
kubectl run dns-test --rm -it --image=busybox:1.36 --restart=Never -- nslookup base
kubectl get endpoints base                         # must show one IP:6379
```

#### A6. The prediction API
```powershell
kubectl apply -f k8s-partie-A/06-api.yaml          # part A version (no probes yet)
kubectl get deploy,rs,pods -l app=bc-api
kubectl logs deploy/bc-api                         # "Modeles v1 charges depuis s3://models/v1/"
kubectl exec deploy/bc-api -- env
kubectl exec deploy/bc-api -- cat /etc/model-config/model-config.yaml

# from your PC
kubectl port-forward svc/bc-api 8000:8000          # terminal 1
.\scripts\test-api.ps1 -Base http://localhost:8000 # terminal 2

# from inside the cluster (load-balancing: watch "served_by" change)
kubectl run curl --rm -it --image=curlimages/curl --restart=Never -- sh
for i in 1 2 3 4 5 6; do curl -s bc-api:8000/api/stats; echo; done
exit
```

#### A7. Front + Ingress (Q12, Q13)
```powershell
kubectl apply -f k8s-partie-A/07-front.yaml
kubectl apply -f k8s/08-ingress.yaml
kubectl get ingress bc-ingress                     # ADDRESS appears after ~30 s
```
Access:
* **Windows, Docker driver**: in an *administrator* terminal run `minikube tunnel` (leave it open) and add
  `127.0.0.1 bc.local` to `C:\Windows\System32\drivers\etc\hosts`.
* **Linux**: add `<output of minikube ip> bc.local` to `/etc/hosts` (no tunnel needed).
* **macOS, Docker driver**: same as Windows (`minikube tunnel` + `127.0.0.1 bc.local`).

```powershell
curl.exe http://bc.local/api/info
start http://bc.local                              # classify the "malin" example, then a regression
```

**Mandatory screenshots, part A**
```powershell
kubectl get deploy,svc,ingress,jobs,cm,secret
```
+ the UI with one classification and one regression.

---

### PART B — Operate the stack

#### B1. Probes and resources (Q14–Q17)
MinIO uses `emptyDir` + `Recreate`, so re-applying `03-minio.yaml` with probes **replaces the MinIO Pod and
wipes the models** (that's exactly Q8). Start with MinIO and re-train, then update the other components:
```powershell
kubectl apply -f k8s/03-minio.yaml
kubectl rollout status deployment/minio
kubectl delete job bc-train-v1
kubectl apply -f k8s/04-train-job-v1.yaml
kubectl wait --for=condition=complete job/bc-train-v1 --timeout=180s

kubectl apply -f k8s/05-redis.yaml
kubectl apply -f k8s/06-api.yaml                   # final version: probes, resources, strategy
kubectl apply -f k8s/07-front.yaml
kubectl get pods -w                                # watch the Pods being replaced
```

**Exp A — readiness** (two terminals)
```powershell
kubectl scale deployment redis --replicas=0
kubectl get pods -l app=bc-api -w                  # READY 1/1 -> 0/1 after ~10 s, RESTARTS unchanged
kubectl get endpoints bc-api                       # <none>
curl.exe -i http://bc.local/api/info               # 503 Service Temporarily Unavailable (nginx)
kubectl scale deployment redis --replicas=1        # Pods return to 1/1 by themselves
```

**Exp B — liveness**
```powershell
$key = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String((kubectl get secret api-secret -o jsonpath="{.data.API_KEY}")))
curl.exe -X POST -H "X-API-Key: $key" http://bc.local/api/admin/break-health
# the response shows which Pod was broken ("pod": "...")
kubectl get pods -l app=bc-api -w                  # RESTARTS 0 -> 1 on that Pod after ~30 s
kubectl describe pod <that-pod>                    # Events: "Liveness probe failed: HTTP probe failed with statuscode: 500"
                                                   #         "Container api failed liveness probe, will be restarted"
```

**Exp C — resources**
```powershell
kubectl top pods
kubectl describe node minikube                     # section "Allocated resources"
kubectl get pod <api-pod> -o jsonpath="{.status.qosClass}"     # Burstable
```

#### B2. Hot configuration change (Q18–Q20)
```powershell
# 1. UI: predict the "benin" example -> P(maligne) ≈ 0.085, threshold 0.5 -> BENIGNE
kubectl get pods -l app=bc-api                     # 2. note names / AGE / RESTARTS
# 3. edit k8s/02-configmaps.yaml: threshold_malin: 0.05
kubectl apply -f k8s/02-configmaps.yaml
# 4. repeat every 15 s until the new value shows up (≈ 30-90 s)
kubectl exec deploy/bc-api -- cat /etc/model-config/model-config.yaml
# 5. UI: predict "benin" again -> now MALIGNE (0.085 >= 0.05); same Pods, same AGE, no restart
kubectl get pods -l app=bc-api

# 6. env var: edit ml-config LOG_LEVEL: "DEBUG"
kubectl apply -f k8s/02-configmaps.yaml
kubectl exec deploy/bc-api -- printenv LOG_LEVEL   # still INFO
kubectl rollout restart deployment/bc-api
kubectl rollout status deployment/bc-api
kubectl exec deploy/bc-api -- printenv LOG_LEVEL   # DEBUG
# 7. put back threshold_malin: 0.5 and LOG_LEVEL: "INFO", apply, rollout restart
```

#### B3. Manual scaling and HPA
```powershell
kubectl scale deployment bc-api --replicas=5
kubectl get pods -l app=bc-api
kubectl apply -f k8s/06-api.yaml                   # back to 3: the file is the reference

kubectl apply -f k8s/09-hpa.yaml
kubectl get hpa bc-api                             # TARGETS <unknown>/50% for ~1 min, then e.g. 3%/50%

# load test (screenshot this):
kubectl get hpa bc-api -w                          # terminal 1
kubectl apply -f k8s/10-load-generator.yaml        # terminal 2 -> TARGETS climbs, REPLICAS 2 -> ... -> 6
kubectl top pods -l app=bc-api
kubectl delete -f k8s/10-load-generator.yaml       # REPLICAS goes back down to 2 after ~5 min
```
> Once the HPA exists, a later `kubectl apply -f k8s/06-api.yaml` resets `replicas` to 3 for a moment and the
> HPA corrects it again. In production you remove `replicas:` from the manifest when an HPA manages it.

#### B4. v2 update and rollback (Q21–Q24)
```powershell
kubectl apply -f k8s/11-train-job-v2.yaml
kubectl logs -f job/bc-train-v2                    # accuracy=0.9474 F1=0.9286 R2=0.9983 MAE=8.01
kubectl apply -f k8s/06-api.yaml                   # strategy + change-cause v1 recorded

.\scripts\watch-api.ps1                            # terminal 2: continuous monitoring (keep it running)

kubectl apply -f k8s/12-api-v2.yaml                # terminal 1
kubectl rollout status deployment/bc-api
kubectl get rs -l app=bc-api                       # new RS = desired, old RS = 0
# UI sidebar now shows API 2.0 / models v2 (forest) and the v2 metrics

# decision: v2 classifies worse -> rollback
kubectl rollout history deployment/bc-api
kubectl rollout undo deployment/bc-api
kubectl rollout status deployment/bc-api
kubectl get rs -l app=bc-api
kubectl rollout history deployment/bc-api          # screenshot: revisions 2 (v2) and 3 (v1)
```
Good practice after the undo: the file is the reference → re-apply `k8s/06-api.yaml`
(kubectl warns that `undo` does not update the configuration remembered by `apply`).

**Mandatory screenshots, part B**: API Pods 0/1 (Exp A) and `Liveness probe failed` event (Exp B);
`kubectl get hpa bc-api -w` under load; `kubectl rollout history` and `kubectl get rs` after the rollback.

#### B5. Diagnosing three common failures (bonus — "diagnostiquer une panne")
| Failure (how to cause it) | What you see | Diagnose with | Fix |
|---|---|---|---|
| Wrong image: `kubectl set image deploy/bc-api api=bc-api:9.9` | `ErrImagePull` → `ImagePullBackOff` on the new Pod; old Pods keep serving (maxUnavailable 0) | `kubectl describe pod` → Events "pull access denied / not found" | `kubectl rollout undo deployment/bc-api` |
| Wrong Service selector: edit `05-redis.yaml` Service selector to `app: base` | Redis Pod Running, but API Pods go 0/1, `/ready` says `redis: false` | `kubectl get endpoints base` → `<none>`; compare `kubectl get pods --show-labels` | Put `app: redis` back, apply |
| Wrong Secret key: change `key: API_KEY` to `key: APIKEY` in 06-api.yaml | New Pod stuck in `CreateContainerConfigError` | `kubectl describe pod` → "couldn't find key APIKEY in Secret default/api-secret" | Fix the key, apply |

Generic triage order: `kubectl get pods` (STATUS / READY / RESTARTS) → `kubectl describe pod` (Events) →
`kubectl logs <pod>` (and `--previous` after a restart) → `kubectl get endpoints <svc>` → `kubectl get events --sort-by=.lastTimestamp`.

### Cleanup
```powershell
.\scripts\cleanup.ps1        # deletes every object of the TP (cluster stays)
minikube stop                # or: minikube delete
```

---

## 4. Deep explanation

### 4.1 The application itself

**Trainer (`app/trainer/train.py`)** loads Breast Cancer Wisconsin from scikit-learn (569 rows × 30 features;
target `0 = malignant`, `1 = benign`) and trains two models on an 80/20 split with a fixed seed:

* **classification** — malignant vs benign on the 30 features;
* **regression** — `mean area` from the 29 *other* features.

`ALGO=linear` → `StandardScaler + LogisticRegression` and `StandardScaler + LinearRegression`;
`ALGO=forest` → `RandomForestClassifier` / `RandomForestRegressor`. It then uploads 3 objects to
`s3://models/<MODEL_VERSION>/` and **exits with code 0**. That "do the work, then exit" lifecycle is why it's a
Job. If MinIO isn't reachable it retries for ~60 s, then exits with an error code, and the Job's `backoffLimit`
takes over.

| | accuracy | F1 (malignant) | R² | MAE |
|---|---|---|---|---|
| v1 linear | 0.9825 | 0.9762 | 0.9958 | 13.89 |
| v2 forest | 0.9474 | 0.9286 | 0.9983 | 8.01 |

**API (`app/api/main.py`)** reads all its configuration from environment variables (no config is baked in
except `APP_VERSION`, set at build time). At startup a background thread tries again and again to download the
models of `MODEL_VERSION` from MinIO. Because of that design, **the process is alive even when it can't work**,
and that's what makes the probes meaningful:

* `/health` (liveness) answers 200 as long as the process isn't "broken". `/api/admin/break-health` flips a
  flag so it returns 500, which simulates a deadlocked process.
* `/ready` (readiness) answers 200 only if **models are loaded AND Redis answers PING**, otherwise 503.
* Every classification **re-reads `/etc/model-config/model-config.yaml`**, which is why the threshold can change
  without a restart. The Redis cache stores the model's raw *probability* (never the decision), so a threshold
  change applies immediately, even to cached inputs.
* Redis holds the counters (`/api/stats`, including which Pod served the request) and a cache with TTL `CACHE_TTL`.

**Front (`app/front/app.py`)** is Streamlit. Its Python code runs **server-side, inside the Pod**, so its HTTP
calls to `http://bc-api:8000` go through cluster DNS. The browser only talks to Streamlit (HTTP + a websocket)
through the Ingress.

**`bc-api:1.0` vs `bc-api:2.0`** come from the same code. Only `--build-arg APP_VERSION` differs, which becomes
`ENV APP_VERSION` in the image and shows up in `/api/info`. The *algorithm* difference comes from the
**models** (`MODEL_VERSION=v2` → forest), not from the image.

> scikit-learn is pinned to the **same version** (1.5.2) in the trainer and the API, because a `joblib` pickle
> should be loaded with the version that produced it.

### 4.2 From Pod to Deployment
A Pod is a single, mortal instance. Nobody watches it, so if you delete it, it's gone. A **Deployment** declares
a *desired state* (`replicas: 3`, this template). It creates a **ReplicaSet**, whose control loop keeps
comparing "desired 3 / actual N" and creates or deletes Pods to match. Pod names
`bc-api-<rs-hash>-<random>` show that ownership chain. The `selector.matchLabels` must equal the template labels:
labels are the *only* link between Deployment → ReplicaSet → Pods, and also between Service → Pods.

### 4.3 Configuration: ConfigMaps and Secrets
Nothing environment-specific lives in the images, so the same image runs anywhere. There are three ways to inject
configuration, and all three are used here:

| Mechanism | Used for | Updated live? |
|---|---|---|
| `envFrom: configMapRef/secretRef` (all keys → env vars, same names) | ml-config, minio-secret into API & Job | ❌ env is fixed at container start |
| `env.valueFrom.configMapKeyRef / secretKeyRef` (one key, *any* env name) | `MINIO_ROOT_USER ← MINIO_ACCESS_KEY`, `API_KEY`, `APP_TITLE` | ❌ |
| `volumes.configMap` mounted as a directory | model-config → `/etc/model-config/model-config.yaml` | ✅ kubelet refreshes it (~1 min), **unless `subPath`** |

ConfigMap `data` is a `map[string]string`. That's why `"6379"` and `"60"` are quoted: an unquoted YAML
integer gets rejected. Secrets are only **base64-encoded**, which is not encryption.

### 4.4 Networking: Services, DNS, Ingress
Each Service gets a stable virtual IP and a DNS name (`base`, `minio`, `bc-api`, `bc-front`, resolvable as
`<name>.default.svc.cluster.local`). It load-balances across the **Ready** Pods whose labels match its selector.
That list is visible with `kubectl get endpoints`. The Redis Deployment is called `redis`, but clients use the
**Service** name `base`. The Deployment name plays no part in networking.

`port` is what clients call and `targetPort` is what the container listens on (bc-front: 80 → 8501).

The **Ingress** is the single entry point from outside. The nginx ingress controller (minikube addon) reads it and
routes by host + path. With `pathType: Prefix`, **the longest matching prefix wins**, so `/api/info` → bc-api and
`/` → bc-front. There's no rewrite, which is why the API serves its routes under `/api/...` itself. The
`proxy-read/send-timeout: 3600` annotations keep Streamlit's websocket from being cut after nginx's default
60 s.

### 4.5 Probes: three questions, three reactions
```
container starts ─► startupProbe (/health every 2 s, up to 30 tries = 60 s)
                     │ success → enables the two others   │ 30 failures → container killed & restarted
                     ▼
        livenessProbe /health every 10 s  ── 3 failures (~30 s) ─► RESTART the container
        readinessProbe /ready every 5 s   ── 2 failures (~10 s) ─► REMOVE the Pod from Service endpoints
                                                                   (no restart; added back when it passes)
```
* **Readiness** is about *dependencies and warm-up* (models loaded, Redis reachable). If it fails, the Pod stops
  getting traffic.
* **Liveness** is about *the process itself*. Restarting only helps when the process is the problem, so it must
  **never** depend on external services (Q15).
* **Startup** protects slow starters (Streamlit gets 120 s, the API 60 s) from being killed by liveness before
  they're up (Q17).

Redis uses an `exec` readiness probe (`redis-cli ping`) and a `tcpSocket` liveness probe. MinIO uses its
built-in `/minio/health/ready|live`.

### 4.6 Resources and QoS
`requests` is what the **scheduler reserves** on the node (see `describe node` → Allocated resources), and the
HPA computes its percentages against it. `limits` are hard caps: CPU above the limit gets *throttled*, memory
above the limit gets the container **OOMKilled**. Here requests < limits, so the QoS class is **Burstable**
(requests = limits → Guaranteed; none → BestEffort, evicted first).

### 4.7 HPA
Every ~15 s the HPA computes
`desired = ceil(current × currentCPU / targetCPU)`, with CPU as % of the **request** (50 % of 100m = 50m per Pod),
clamped to [2, 6]. With 3 Pods at 150 % it asks for ceil(3 × 150/50) = 9 → capped at 6. Scale-down waits for a
5-minute stabilization window, so the HPA doesn't flap. It needs **metrics-server** (that's why TARGETS shows
`<unknown>` at first) and **CPU requests** on the container.

### 4.8 Rolling update and rollback
Changing the Pod template (image, env…) creates a **new ReplicaSet**. With `maxSurge: 1, maxUnavailable: 0`
the controller: creates 1 new Pod (4 total) → waits until it's **Ready** (v2 models loaded + Redis OK) → removes
1 old Pod → repeats. Capacity never drops and traffic only reaches ready Pods, so the monitoring loop shows
`1.0 v1` and `2.0 v2` mixed for a few seconds and no errors. The old ReplicaSet is kept at 0 replicas
(`revisionHistoryLimit: 5`). `rollout undo` simply scales the old one back up and the new one down, and the
undone revision gets renumbered (1 → 3). `kubernetes.io/change-cause` is what fills the CHANGE-CAUSE column of
`rollout history`.

Because `MODEL_VERSION` lives **in the Pod template** next to the image, the image and its models are versioned
together and roll back together (Q23).

### 4.9 What would change in production
* Persistent MinIO storage: a PVC instead of `emptyDir` (or a StatefulSet / managed S3).
* Secrets kept out of Git: Sealed Secrets, SOPS, External Secrets + Vault, plus etcd encryption at rest and RBAC.
* Remove `replicas:` from the Deployment once an HPA manages it.
* Add a `preStop: sleep 5` to the API so nginx stops routing to a terminating Pod before it shuts down.
* A model registry / separate model versions per task (keep v1 classifier + v2 regressor, see Q22).

Full answers to Q1–Q24 (in French, for your report): **`docs/COMPTE_RENDU.md`**.

---

## 5. CI/CD with GitHub Actions (continuation of the TP)

```
 git push ──► GitHub ──► CI · ci.yml (GitHub runner, ubuntu-latest)          every push and pull request
                           throw-away Minikube → build 3 images (docker-env) → Secrets from GitHub
                           → apply 02…07 in TP order → smoke-test.sh (info, 2 classifications,
                             regression, 401 without key)                     red → nothing is deployed
                                   │ green, push on main
                                   ▼
                         CD · cd.yml (self-hosted runner = your PC, next to Minikube)
                           docker build bc-api:<sha> → minikube image load → kubectl set image
                           → rollout status → test http://bc.local (new version served + 1 prediction)
                           → if anything fails after the update: rollout undo to the previous revision
```

Why a self-hosted runner for the CD? Minikube lives on your PC; a GitHub cloud runner can't reach it.

### 5.1 One-time setup

**1. Put the project on GitHub** (a **private** repo is recommended, see the security note below).
Every `01-secrets.yaml` (in `k8s/` and `k8s-partie-A/`) is now in `.gitignore`: it stays on your PC and never goes to Git (Q5).
```powershell
cd tp-ml-k8s
git init -b main
git add .
git status                      # check that no 01-secrets.yaml is listed
git commit -m "TP Kubernetes + CI/CD"
git remote add origin https://github.com/<your-user>/tp-ml-k8s.git
git push -u origin main
```
If `01-secrets.yaml` was already committed earlier: `git rm --cached k8s/01-secrets.yaml`, commit, and treat
those values as leaked (change them).

**2. GitHub secrets**: *Settings › Secrets and variables › Actions › New repository secret*:

| Name | Value |
|---|---|
| `MINIO_ACCESS_KEY` | same value as in your local `k8s/01-secrets.yaml` (decoded) |
| `MINIO_SECRET_KEY` | same |
| `API_KEY` | same |

The CI recreates `minio-secret` and `api-secret` from them with `kubectl create secret`. The CD doesn't need
them: it uses the Secrets already in your cluster.

**3. Tools on the PC.** You already have Docker Desktop, Minikube and kubectl. Also install **PowerShell 7**,
which the CD steps run in (`shell: pwsh`):
```powershell
winget install --id Microsoft.PowerShell -e
```

**4. Self-hosted runner**: *Settings › Actions › Runners › New self-hosted runner › Windows / x64*.
Run the commands GitHub shows in a folder **outside** the project (e.g. `C:\actions-runner`). During `config.cmd`:
* keep the default labels (`self-hosted`, `Windows`, `X64`): `cd.yml` asks for `[self-hosted, Windows]`;
* answer **N** to "run as service".

Then start it in a normal terminal and leave it open:
```powershell
cd C:\actions-runner
.\run.cmd                         # "Listening for Jobs"
```
> ⚠️ Don't install it as a Windows service. A service runs under another account (NETWORK SERVICE), which
> doesn't see *your* `~/.kube/config`, `~/.minikube` or Docker Desktop. Running `run.cmd` in your own session does.

**5. Cluster ready on the PC.** The CD only updates `bc-api`, so the stack must already be deployed (end of part A/B).
`minikube tunnel` must be running in an **administrator** terminal, and `127.0.0.1 bc.local` must be in the hosts file.
Check with `curl.exe http://bc.local/api/info`.

### 5.2 Demo scenarios (and the screenshots worth taking)

Keep `.\scripts\watch-api.ps1` running in a terminal the whole time, and the **Actions** tab open.

**A. Green path: a change goes to production by itself.**
Make a visible change, e.g. in `app/api/main.py` add `"pipeline": "github-actions",` to the dict returned by `info()`.
```powershell
git commit -am "api: expose pipeline in /api/info" ; git push
```
CI runs (≈ 8–12 min, mostly image builds). When it's green, CD starts on your PC. `watch-api.ps1` switches from
`1.0 v1 …` to `<short-sha> v1 …` **with no `ERREUR` line** (maxSurge 1 / maxUnavailable 0 + readiness, as in Q21).
📷 Actions tab with CI ✅ and CD ✅ · `kubectl rollout history deployment/bc-api` showing `CD : bc-api:<sha>` · the watch output.

**B. The CI blocks a broken version.**
Break the readiness, e.g. in `ready()` replace `ok = all(checks.values())` with `ok = False`, then commit and push.
In the CI, `rollout status deployment/bc-api` times out and the "Diagnostic" step prints the 0/1 Pods. CI ❌ means
**CD is skipped**, and `bc.local` keeps serving the previous version. Revert the change with
`git revert HEAD ; git push`.
📷 CI red with the failing step, CD "skipped", `watch-api.ps1` unchanged.

**C. The CD rolls back by itself.**
Stop `minikube tunnel` (Ctrl+C), then push a harmless change. CI ✅ → CD: the rolling update succeeds, but the smoke
test can't reach `bc.local` → **"Rollback si echec"** restores the previous revision. Restart the tunnel afterwards.
📷 CD log showing the failed smoke test and the rollback · `kubectl get rs -l app=bc-api`.

### 5.3 How the workflows differ from the slides (and why)

| Slides | Here | Why |
|---|---|---|
| `kubectl set image … bc-api=…` | `… api=…` | Our container was renamed `api` in 06-api.yaml. With `bc-api` the command fails: *unable to find container named "bc-api"*. |
| `github.sha` in `cd.yml` | `github.event.workflow_run.head_sha` | In a `workflow_run`, `github.sha` is the latest commit of main, not necessarily the one the CI tested. |
| `docker build -t bc-api:<sha> app/api` | `+ --build-arg APP_VERSION=<short sha>` | Otherwise the image says `1.0` (Dockerfile default) and you can't see in `/api/info` which version is live. |
| `rollout undo` on any failure | `undo --to-revision=<revision before>`, only if it changed | If `set image` itself failed, a plain `undo` would go back one revision too far. |
| `curl -f /api/info` | `smoke-test.sh` (CI) · new version served + 1 prediction (CD) | `/api/info` answers 200 even with no models loaded, so it proves little on its own. |
| — | the CD runs only for a **push** on main, one at a time (`concurrency`) | A PR targeting main must not deploy, and two deploys must not overlap. |

### 5.4 Good to know
* **"The file is the reference" vs CD.** After a CD run, the live Deployment uses `bc-api:<sha>` while
  `k8s/06-api.yaml` still says `bc-api:1.0`. Re-applying that file brings back 1.0. A real GitOps setup would
  commit the new tag into the manifest (or use Kustomize/Helm + Argo CD).
* **Old images pile up** in Minikube: `minikube image ls | findstr bc-api` then `minikube image rm bc-api:<sha>`.
* **Security.** A self-hosted runner executes the repo's workflow code on your PC. Here only `ci.yml` (cloud
  runner) runs for pull requests, and the CD only runs after a push to main. Keep the repo **private** anyway.
  On a public repo, a malicious workflow change could otherwise run on your machine.
* **Manual redeploy**: Actions › CD › *Run workflow*. This deploys the latest commit of main **without** waiting for the CI.

<!-- demo C -->
<!-- demo C bis -->
