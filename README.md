# 10-Year Coronary Heart Disease (CHD) Risk Prediction

An end-to-end machine learning classification service that predicts the **10-year risk of coronary heart disease (`TenYearCHD`)** using clinical and lifestyle parameters informed by South Indian cardiovascular disease (CVD) literature. Built for **Machine Learning Zoomcamp 2026 — Capstone 1**.

---

## Problem Description

Cardiovascular disease (CVD) is a leading cause of mortality globally, with South Asian—and specifically South Indian—populations experiencing elevated risk at younger ages and lower body mass thresholds than Western cohorts. Standard Western risk calculators often underestimate CVD risk in South Indian populations (Sasikumar et al., 2023), and regional clinical studies demonstrate that nearly half of myocardial infarction patients present with a BMI below 23 kg/m² (Meenakshisundaram et al., 2010), underscoring the need to evaluate multi-factor metabolic and lifestyle interactions rather than single metrics alone.

### Objective
Build, evaluate, and deploy a reproducible machine learning web service that accepts patient health parameters (**age, sex, blood pressure, cholesterol, glucose/diabetes status, smoking intensity, and BMI**) and returns:
1. A predicted **10-year CHD probability** (`0.0–1.0`).
2. A **binary risk classification** (`low` / `high`) using a validation-tuned screening threshold that prioritizes **Recall** and **ROC-AUC**.

### Why the Framingham Heart Study Dataset?
Using the **Framingham Heart Study** dataset (~4,240 patient records, 16 columns), this project mirrors the clinical benchmark commonly recalibrated for South Indian cohorts (Sasikumar et al., 2023). Because the target class (`TenYearCHD`) is imbalanced (~15% positive), evaluation prioritizes **ROC-AUC** and **Precision-Recall AUC (`average_precision_score`)** over raw accuracy.

---

## Dataset

* **Source:** [Kaggle — Framingham Heart Study](https://www.kaggle.com/datasets/noeyislearning/framingham-heart-study)
* **Local path:** `data/framingham.csv`
* **Rows / Columns:** ~4,240 records, 15 features + 1 binary target (`TenYearCHD`).
* **How to obtain:**
  The CSV (188 KB) is included in this repository. To fetch it again, download `framingham_heart_study.csv` from Kaggle and save it as `data/framingham.csv`.

---

## Project Architecture & Deliverables

```text
heart-disease-risk-prediction/
├── data/
│   └── framingham.csv          # Raw dataset (not modified in place)
├── models/
│   └── model.bin               # Serialized sklearn Pipeline (preprocessor + best model)
├── features.py                 # Column names and feature engineering, shared by all scripts
├── notebook.ipynb              # Full EDA, feature engineering, model comparison & tuning
├── train.py                    # Reproducible script: trains final pipeline & saves models/model.bin
├── predict.py                  # FastAPI web service loading models/model.bin
├── test_service.py             # Sample client script sending JSON requests to /predict
├── load_test.py                # Concurrent requests, to trigger the Kubernetes autoscaler
├── k8s/
│   ├── kind-config.yaml        # Local cluster, with the service port mapped to localhost
│   ├── deployment.yaml         # Pods, resource limits, health probes, rolling updates
│   ├── service.yaml            # NodePort service on port 30080
│   └── hpa.yaml                # Autoscaling from 2 to 4 pods on CPU usage
├── requirements.txt            # Pinned Python dependencies
├── Dockerfile                  # Container image definition for predict.py
├── .dockerignore
├── implementation_guide.md     # Technical specification
└── README.md
```

---

## Results

Models were tuned with 5-fold stratified cross-validation on the training split (60/20/20 split, seed 42).

| Model | CV ROC-AUC | Validation ROC-AUC | Validation PR-AUC |
| --- | --- | --- | --- |
| **Logistic Regression** (selected) | **0.743** | **0.691** | **0.312** |
| XGBoost | 0.738 | 0.678 | 0.291 |
| Random Forest | 0.737 | 0.678 | 0.299 |
| Decision Tree | 0.709 | 0.637 | 0.226 |

The first three are within one standard deviation of each other, so the simplest was a reasonable winner. The threshold of **0.32** has the best validation F1 among thresholds with recall of at least 0.75.

Test set, scored after refitting on train + validation:

| ROC-AUC | PR-AUC | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| 0.700 | 0.297 | 0.201 | 0.876 | 0.328 |

### Limitations

* **Many false alarms.** The model finds 113 of 129 true cases in the test set, but flags 561 of 848 patients to do it.
* **`chd_probability` is a risk score, not a calibrated probability.** Class weighting pushes scores up: the test mean is 0.43, while the actual CHD rate is 0.15. Use it for ranking and for comparison with the threshold.
* **Not validated on South Indian patients.** The training cohort is from Framingham, Massachusetts. The Asian-Pacific BMI tiers add context but do not recalibrate the model.
* The engineered features did not measurably improve ROC-AUC (see the ablation in the notebook).
* This is a course project, not a medical device.

---

## Getting Started

Requires Python 3.14.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Train

```bash
python train.py
```

This compares the models, prints the test metrics and writes `models/model.bin`. It takes about a minute on a 22-thread laptop. Use `--n-jobs` to limit the number of parallel workers.

To re-run the notebook:

```bash
jupyter nbconvert --to notebook --execute --inplace notebook.ipynb
```

### Run the service

```bash
uvicorn predict:app --host 0.0.0.0 --port 9696
```

Then, in a second terminal:

```bash
python test_service.py
```

### Run with Docker

```bash
docker build -t chd-risk .
docker run --rm -p 9696:9696 chd-risk
```

### Deploy to Kubernetes

This runs the same image on a local [kind](https://kind.sigs.k8s.io/) cluster. It needs Docker, [kubectl](https://kubernetes.io/docs/tasks/tools/) and [kind](https://kind.sigs.k8s.io/docs/user/quick-start/#installation) (tested with v0.33.0).

```mermaid
flowchart LR
    client[Client] -->|localhost:30080| svc[Service<br/>NodePort]
    svc --> p1[Pod]
    svc --> p2[Pod]
    svc -.-> p3[Up to 4 pods]
    metrics[metrics-server] -->|CPU usage| hpa[HPA]
    hpa -->|sets replicas| dep[Deployment]
    dep --> p1
    dep --> p2
    dep -.-> p3
```

**1. Create the cluster and load the image.** kind cannot see local Docker images until they are loaded.

```bash
kind create cluster --config k8s/kind-config.yaml
docker build -t chd-risk:v1 .
kind load docker-image chd-risk:v1 --name chd-risk
```

**2. Install metrics-server**, which gives the autoscaler its CPU readings. The patch is needed because kind's kubelet certificates are self-signed.

```bash
kubectl apply -f https://github.com/kubernetes-sigs/metrics-server/releases/download/v0.9.2/components.yaml
kubectl patch -n kube-system deployment metrics-server --type=json \
  -p '[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--kubelet-insecure-tls"}]'
```

**3. Deploy and test.**

```bash
kubectl apply -f k8s/deployment.yaml -f k8s/service.yaml -f k8s/hpa.yaml
kubectl rollout status deployment/chd-risk
python test_service.py http://localhost:30080
```

**4. Watch it scale.** Run the load test in one terminal and `kubectl get hpa -w` in another. The pod count returns to 2 about five minutes after the load stops.

```bash
python load_test.py --seconds 60
```

**5. Release a new version without downtime**, and roll it back.

```bash
docker build -t chd-risk:v2 .
kind load docker-image chd-risk:v2 --name chd-risk
kubectl set image deployment/chd-risk chd-risk=chd-risk:v2
kubectl rollout status deployment/chd-risk
kubectl rollout undo deployment/chd-risk
```

**6. Clean up.**

```bash
kind delete cluster --name chd-risk
```

Design choices:

* **Startup probe.** Importing scikit-learn and loading the model takes several seconds on a limited CPU. The startup probe allows for this, so the liveness probe does not restart a pod that is still loading.
* **Zero-downtime rollouts.** `maxUnavailable: 0` keeps every old pod until its replacement is ready, and a 5-second `preStop` delay lets the Service stop routing to a pod before it exits.
* **Sizing.** Each pod requests 150m CPU. With an earlier setting of 200m and 5 pods, the fifth stayed `Pending` on a 2-CPU machine, and a full deployment left no room for the extra pod a rollout needs.

---

## API

Interactive documentation is at `http://localhost:9696/docs`.

* `GET /health` returns `{"status": "ok", "model": "logistic_regression"}`.
* `POST /predict` scores one patient:

```bash
curl -X POST http://localhost:9696/predict \
  -H "Content-Type: application/json" \
  -d '{"male": 1, "age": 54, "education": 2, "current_smoker": 1, "cigs_per_day": 15,
       "bp_meds": 0, "prevalent_stroke": 0, "prevalent_hyp": 1, "diabetes": 1,
       "tot_chol": 240, "sys_bp": 148, "dia_bp": 92, "bmi": 22.6, "heart_rate": 78,
       "glucose": 135}'
```

```json
{"chd_probability": 0.759, "risk_level": "high", "threshold": 0.32}
```

`education`, `cigs_per_day`, `bp_meds`, `tot_chol`, `bmi`, `heart_rate` and `glucose` may be omitted; the pipeline imputes them. Unknown fields and out-of-range values return HTTP 422.

---

## Test Evidence

### train the model (`python train.py`)
[Output logs](test_evidece/test_run_logs.txt)
### Smoke test (`python test_service.py`)
![Terminal output of test_service.py with all checks passed](test_evidence/test_service_evidence.jpg)
![Test uvicorn API](test_evidence/test_uvicorn_evidence.jpg)

### Interactive API docs
![Swagger UI showing a /predict response](test_evidence/test_api_1.jpg)
![Evidence two](test_evidence/test_api_2.jpg)
![Evidence for curl command](test_evidence/test_curl.jpg)

### Docker container
![Service running in Docker and passing the smoke test](test_evidence/docker_build_evidence.jpg)
![test service for docker](test_evidence/run_test_service_for_docker.jpg)

### Kubernetes
[Output logs](test_evidence/kubernetes_test_logs.txt): smoke test, autoscaling under load, and requests sent during a rollout, a rollback and a pod deletion.
