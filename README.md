# MLOps Sentiment Analysis Pipeline

A complete MLOps pipeline for sentiment analysis using Qwen2.5 LLM, covering experimentation, model serving, A/B testing, drift monitoring, and Kubernetes canary deployments.

## Architecture

### Part A — MLflow Experimentation
```
Data → Few-Shot Prompting (Qwen2.5) → MLflow Tracking → Model Registry
                                            ↓
                              Quantization (bitsandbytes 4-bit)
                                            ↓
                              Champion (fp16) + Challenger (quantized)
```

### Part B — Production MLOps
```
Traffic (80%) → V1 vLLM Server (fp16)     ┐
                                            ├→ Drift Monitor (Evidently)
Traffic (20%) → V2 vLLM Server (4-bit)    ┘         ↓
                                              Prometheus Metrics
FastAPI Router (port 8000)                            ↓
      ↓                                        Grafana Dashboard
  /predict → 80/20 split
  /stats   → A/B metrics
  /logs    → JSONL predictions

k3d Kubernetes Cluster:
  Argo Rollouts → Canary Strategy (20% → 50% → 80% → 100%)
       ↓
  AnalysisRun → sentiment-analysis-job (drift check)
       ↓
  Prometheus → sentiment_drift_score < 0.5 → Promote ✅
```

## Stack

| Component | Technology |
|-----------|-----------|
| LLM | Qwen2.5-0.5B / Qwen2.5-1.5B |
| Model Serving | vLLM 0.18.0 |
| Experiment Tracking | MLflow 2.17.0 |
| Traffic Router | FastAPI + httpx |
| Drift Monitoring | Evidently AI |
| Metrics | Prometheus + Pushgateway |
| Dashboards | Grafana |
| Container Orchestration | k3d (Kubernetes in Docker) |
| Canary Deployments | Argo Rollouts |
| GitOps | ArgoCD |
| Quantization | bitsandbytes 4-bit (NF4) |

## Project Structure

```
mlops-sentiment-pipeline/
├── k8s/
│   ├── rollout.yaml              # Argo Rollouts canary strategy
│   ├── analysis-template.yaml   # Automated drift analysis gate
│   ├── service.yaml             # Stable + canary services
│   ├── configmap.yaml           # MLflow/environment config
│   └── pushgateway-servicemonitor.yaml  # Prometheus scraping
├── serving/
│   └── traffic_router.py        # FastAPI A/B router (80/20 split)
├── monitoring/
│   ├── drift_detector.py        # Evidently drift detection
│   ├── send_predictions.py      # Test prediction sender
│   ├── analysis_entrypoint.sh   # AnalysisRun entrypoint
│   └── Dockerfile.analysis      # Analysis job container
└── quantization/
    └── quantize_model.py        # Model quantization script
```

## Key Results

| Metric | V1 (fp16) | V2 (4-bit quantized) |
|--------|-----------|----------------------|
| Avg Latency | ~123ms | ~237ms |
| Label Accuracy | positive/negative ✅ | positive/negative ✅ |
| Drift Score | — | 0.0 (no drift) |
| GPU Memory | ~3GB | ~1.5GB |

## Part A: MLflow Experimentation

- Ran few-shot prompting experiments (1-shot, 3-shot, 5-shot) with Qwen2.5
- Tracked parameters, metrics, and artifacts in MLflow
- Applied bitsandbytes 4-bit quantization as challenger model
- Registered champion (fp16) and challenger (quantized) in MLflow Model Registry

## Part B: Production MLOps

### 1. Model Serving with vLLM
Both V1 and V2 served via vLLM OpenAI-compatible API on separate ports (8001/8002).

### 2. A/B Testing
FastAPI traffic router splits 80% of traffic to V1, 20% to V2. Tracks per-model latency and label distribution via `/stats` endpoint.

```bash
curl -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"text": "I love this product!"}'

# {"label": "positive", "model_version": "v1", "latency_ms": 123.4}
```

### 3. Drift Monitoring
Evidently AI compares V1 (reference) vs V2 (current) prediction distributions. Result: `drift_detected: False`, `drift_share: 0.0` — quantization did not cause meaningful distributional shift.

### 4. k3d Canary Deployment
Argo Rollouts manages progressive traffic shifting with automated analysis:
- Step 1: 20% canary → AnalysisRun (drift check via Prometheus)
- Step 2: 50% → pause 30s
- Step 3: 80% → pause 30s  
- Step 4: 100% promote ✅

The `sentiment_drift_score` metric is pushed to Prometheus Pushgateway by the analysis job and queried by Argo Rollouts to gate promotion.

## Infrastructure

```bash
# Create k3d cluster
bash infrastructure/k3d/manage-cluster.sh create cluster2

# Apply manifests
kubectl apply -f k8s/

# Trigger canary rollout
kubectl patch rollout sentiment-model --type='json' -p='[
  {"op": "replace", "path": "/spec/template/spec/containers/0/env/0/value", "value": "v2-quantized"}
]'

# Monitor rollout
kubectl get rollout sentiment-model
kubectl get analysisrun
```

## Notes

- GPTQ quantization was attempted but faced version conflicts between `gptqmodel 7.1.0` (requires `transformers>=5.4.0`) and `vLLM 0.18.0` (requires `transformers<5`). bitsandbytes 4-bit was used as a practical alternative.
- Experiments run on Google Colab (T4 GPU) due to CPU-only local VM constraints.
- k3d deployment uses a lightweight placeholder container (FastAPI mock) instead of full vLLM, as no GPU is available locally.
