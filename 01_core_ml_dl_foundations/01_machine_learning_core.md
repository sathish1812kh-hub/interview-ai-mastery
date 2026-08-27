# 01. Core Machine Learning Foundations

---

## 🌟 Layer 1: The Intuition & Mental Model (Developer Perspective)

- **The Big Picture**: Machine Learning (ML) replaces thousands of brittle, hardcoded `if/else` backend business rules with a mathematical function that automatically learns optimal weights from historical production data.
- **Supervised Learning (Stripe Fraud Detection API)**:
  - **Training Input**: 10 million historical payment payloads `(card_country, tx_amount, ip_velocity)` labeled with `is_fraud: 1` or `is_fraud: 0`.
  - **Inference**: Given a new incoming payment request, the model calculates the exact probability $P(\text{fraud} \mid X)$ in $<10\text{ms}$.
- **Unsupervised Learning (Spotify User Recommendation Clustering)**:
  - **Training Input**: 500 million user listening logs with zero manual genre labels.
  - **Inference**: Uses k-means / PCA embeddings to discover 50 distinct mathematical clusters (e.g. "Late Night Lo-Fi Coding Beats" vs "Morning Cardio Pop") based purely on acoustic feature proximity.
- **Reinforcement Learning (Uber Dynamic Surge Pricing & Driver Dispatch)**:
  - **Environment**: City street grid with real-time passenger demand spikes.
  - **Agent Action**: Dynamically adjust ride multiplier ($1.2\times, 1.5\times$) and reposition idle drivers.
  - **Reward Signal**: $+10$ for completed ride within 4 minutes, $-20$ for rider cancellation due to long ETA. Learns an optimal dispatch policy over millions of simulated trips.
- **Why It Matters**: Forms the core intelligence layer powering real-time fraud prevention, automated pricing, and recommendation microservices.

---

## ⚙️ Layer 2: Deep Theory & Under-the-Hood Mechanics

```mermaid
flowchart TD
    subgraph ML_Optimization_Loop["Production Machine Learning Optimization Loop"]
        Features["1. Feature Vector X in R^D (e.g., spend_velocity, ip_distance)"] --> Hypothesis["2. Hypothesis Model: y_pred = f(X; theta)"]
        Hypothesis --> LossEval["3. Compute Loss: L(y_true, y_pred) + lambda * R(theta)"]
        LossEval --> AnalyticalGrad["4. Compute Gradients: nabla_theta L"]
        AnalyticalGrad --> Optimizer["5. Optimizer Step: theta = theta - lr * Delta(theta)"]
        Optimizer -->|Iterate Batches| Hypothesis
    end
```

### 1. Mathematical Formulation of Empirical Risk Minimization (ERM)
- **Objective Function**:
  $$\theta^* = \arg\min_{\theta} \frac{1}{N} \sum_{i=1}^{N} \mathcal{L}(y_i, f(x_i; \theta)) + \lambda \mathcal{R}(\theta)$$
  - $X \in \mathbb{R}^{N \times D}$: Production feature matrix.
  - $y \in \mathbb{R}^N$: Ground-truth target vector.
  - $\theta = \{W, b\}$: Model parameter tensor.
  - $\lambda \mathcal{R}(\theta)$: Regularization penalty preventing overfitting.

### 2. Loss Functions Taxonomy
- **Mean Squared Error (MSE - L2 Regression)**:
  - Equation: $\mathcal{L}_{\text{MSE}} = \frac{1}{N}\sum_{i=1}^N (y_i - \hat{y}_i)^2$
  - Production Use: Predicting continuous variables (e.g. AWS monthly cloud bill, server latency).
- **Mean Absolute Error (MAE - L1 Regression)**:
  - Equation: $\mathcal{L}_{\text{MAE}} = \frac{1}{N}\sum_{i=1}^N |y_i - \hat{y}_i|$
  - Production Use: Robust regression when training data contains extreme outlier spikes (e.g. network latency jitter).
- **Binary Cross-Entropy (BCE / Log Loss)**:
  - Equation: $\mathcal{L}_{\text{BCE}} = -\frac{1}{N}\sum_{i=1}^N \left[ y_i \ln(\hat{y}_i) + (1 - y_i)\ln(1 - \hat{y}_i) \right]$
  - Production Use: Two-class classification (e.g. Stripe fraud vs legitimate, Spam vs Ham).
- **Categorical Cross-Entropy (Multi-Class)**:
  - Equation: $\mathcal{L}_{\text{CCE}} = -\sum_{k=1}^K y_k \log(\hat{y}_k)$ where $\hat{y}_k = \frac{e^{z_k}}{\sum_j e^{z_j}}$ (Softmax).
  - Production Use: Routing support tickets to 1 of 20 engineering queues.
- **Focal Loss (Extreme Class Imbalance - Lin et al.)**:
  - Equation: $\mathcal{L}_{\text{Focal}} = -\alpha_t (1 - p_t)^\gamma \log(p_t) \quad (\gamma \approx 2)$
  - Production Use: Ad-click prediction (CTR $<0.1\%$) and cybersecurity intrusion detection.

### 3. Optimization Engines (Gradient Descent Family)
- **Mini-Batch SGD with Momentum**:
  - Velocity: $v_t = \gamma v_{t-1} + \eta \nabla_\theta \mathcal{L}(\theta)$
  - Update: $\theta_{t+1} = \theta_t - v_t$
  - Mechanics: Dampens oscillations across narrow ravines, accelerating convergence along consistent gradient trajectories.
- **Adam (Adaptive Moment Estimation - Kingma & Ba)**:
  - First Moment (Mean): $m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$
  - Second Moment (Uncentered Variance): $v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$
  - Bias Corrections: $\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}$
  - Update: $\theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{\hat{v}_t} + \epsilon} \hat{m}_t$
- **AdamW (Decoupled Weight Decay - Loshchilov & Hutter)**:
  - Standard in modern Transformers; applies weight decay directly to parameters $\theta_t$ rather than mixing into gradient moments $m_t$.

### 4. Bias-Variance Tradeoff & Regularization
- **Expected Generalization Error Decomposition**:
  $$\mathbb{E}[(y - \hat{f}(x))^2] = \text{Bias}[\hat{f}(x)]^2 + \text{Var}[\hat{f}(x)] + \sigma^2$$
  - **High Bias (Underfitting)**: Model is too simplistic (e.g. Linear regression on complex non-linear API logs).
  - **High Variance (Overfitting)**: Model memorizes training noise and fails on unseen production test traffic.
- **L1 Regularization (Lasso)**: Adds penalty $\lambda \sum |w_j|$; drives uninformative weights to exact zero (automated feature selection).
- **L2 Regularization (Ridge / Weight Decay)**: Adds penalty $\frac{1}{2}\lambda \sum w_j^2$; smoothly contracts weights toward zero without setting them to zero.

---

## 🏢 Layer 3: Real-Time Production Use Case & System Architecture

### Scenario: Stripe-Scale 10,000 RPS Real-Time Payment Fraud Scoring Engine (<25ms SLA)

```mermaid
sequenceDiagram
    autonumber
    actor Customer as Shopper Checkout
    participant POS as Stripe API Gateway (Envoy / Go)
    participant Redis as Feast Feature Store (Redis In-Memory)
    participant Triton as Triton Inference Cluster (XGBoost ONNX)
    participant Rules as Payment Rule Engine

    Customer->>POS: POST /v1/charges {card_id: "c_99", amount: 1450.00, ip: "198.51.100.4"}
    POS->>Redis: MGET [card:c_99:avg_spend_30d, ip:198:tx_count_10m, card:c_99:geo_drift_km]
    Redis-->>POS: Return Feature Vector: [avg_spend: 38.20, tx_count: 8, geo_drift: 1200]
    POS->>Triton: Forward 32-Feature Tensor to XGBoost Model
    Triton->>Triton: Evaluate 500 Boosted Decision Trees (Latency: 1.8ms)
    Triton-->>POS: Fraud Probability P(Fraud) = 0.948
    POS->>Rules: Evaluate Decision Policy (P > 0.85 -> Step-Up 3D Secure Auth)
    Rules-->>POS: Challenge Required
    POS-->>Customer: Trigger Biometric Push Notification Challenge to Mobile Banking App
```

---

## 🛠️ Layer 4: Production Tech Stack & Practical Code

### Production Tech Stack
- **Algorithms**: `xgboost`, `lightgbm`, `catboost`, `scikit-learn`.
- **Feature Store**: `Feast`, `Tecton`, `Hopsworks`.
- **Experiment Registry**: `MLflow`, `Weights & Biases`.
- **Inference Runtime**: `Triton Inference Server`, `ONNX Runtime`.

### Production Code: End-to-End XGBoost Fraud Detection Pipeline with MLflow & Early Stopping

```python
import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
import xgboost as xgb

# 1. Initialize MLflow Experiment Tracking
mlflow.set_experiment("production_stripe_fraud_scoring")

with mlflow.start_run(run_name="xgboost_fraud_v1"):
    # 2. Simulate 100k Real-Time Transaction Feature Logs (2% Fraud Imbalance)
    np.random.seed(42)
    n_samples = 100_000
    
    df = pd.DataFrame({
        "tx_amount_usd": np.random.exponential(scale=50.0, size=n_samples),
        "tx_velocity_last_10m": np.random.poisson(lam=2, size=n_samples),
        "geo_distance_from_home_km": np.random.exponential(scale=20.0, size=n_samples),
        "is_foreign_ip": np.random.binomial(n=1, p=0.05, size=n_samples),
        "is_fraud": np.random.binomial(n=1, p=0.02, size=n_samples)
    })

    X = df.drop(columns=["is_fraud"])
    y = df["is_fraud"]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 3. Compute scale_pos_weight to balance 2% fraud class
    scale_pos_weight = (len(y_train) - sum(y_train)) / sum(y_train)
    
    params = {
        "objective": "binary:logistic",
        "eval_metric": "aucpr", # Area under precision-recall curve for imbalanced data
        "learning_rate": 0.03,
        "max_depth": 6,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "scale_pos_weight": scale_pos_weight,
        "tree_method": "hist",
        "random_state": 42
    }
    mlflow.log_params(params)

    # 4. Train with Early Stopping
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)

    model = xgb.train(
        params=params,
        dtrain=dtrain,
        num_boost_round=1000,
        evals=[(dtrain, "train"), (dval, "val")],
        early_stopping_rounds=40,
        verbose_eval=False
    )

    # 5. Evaluate Generalization Metrics
    val_probs = model.predict(dval)
    pr_auc = average_precision_score(y_val, val_probs)
    roc_auc = roc_auc_score(y_val, val_probs)

    mlflow.log_metric("val_pr_auc", pr_auc)
    mlflow.log_metric("val_roc_auc", roc_auc)
    print(f"Validation PR-AUC: {pr_auc:.4f} | ROC-AUC: {roc_auc:.4f}")

    # 6. Export to MLflow Model Registry / ONNX
    mlflow.xgboost.log_model(model, artifact_path="fraud_model")
```

---

## 🚨 Layer 5: Edge Cases, Failure Modes & Staff-Level War Stories

- **Feature Leakage via Preprocessing Scalers**:
  - *Symptom*: Model scores 99.9% AUC offline, but achieves 51% (random guess) in production.
  - *Root Cause*: Developer called `scaler.fit_transform()` on the full dataset before splitting into train/test, leaking future test distributions into training.
  - *Staff-Level Fix*: Enforce `sklearn.pipeline.Pipeline` where fit is called exclusively on historical training splits.
- **Concept Drift during Flash Sales / Black Friday**:
  - *Symptom*: Normal user purchase velocity spikes $5\times$ during holiday shopping, causing the fraud model to falsely decline 25% of legitimate checkouts.
  - *Root Cause*: Input covariate distribution $P(X)$ shifted rapidly.
  - *Staff-Level Fix*: Deploy automated **Population Stability Index (PSI)** monitors with EvidentlyAI to detect feature drift and trigger retraining.
- **The Metric Trap: High Accuracy on Imbalanced Data**:
  - *Symptom*: A developer reports 98% accuracy on a fraud model with 2% fraud prevalence.
  - *Root Cause*: A dummy model predicting "Always Non-Fraud" achieves 98% accuracy while catching 0 actual criminals.
  - *Staff-Level Fix*: Ban raw Accuracy for imbalanced problems; mandate **PR-AUC (Precision-Recall AUC)** and expected monetary loss matrices.
