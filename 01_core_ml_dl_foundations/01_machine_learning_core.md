# 01. Core Machine Learning Foundations

---

## 🌟 Layer 1: The Intuition & Mental Model (ELI5)

- **The Big Picture**: Machine Learning (ML) is teaching computers to recognize patterns from historical experience rather than writing millions of hardcoded `if/else` rules.
- **Supervised Learning (The Guided Student)**:
  - You provide labeled flashcards: `(Image of Apple -> "Apple")`.
  - The model guesses, checks the label, and adjusts its internal dials based on the error.
- **Unsupervised Learning (The Detective Sorting Clues)**:
  - You provide unlabeled data: 1,000 mixed fruits with zero labels.
  - The model discovers hidden mathematical geometry, clustering data into piles based on color, texture, and size.
- **Reinforcement Learning (The Video Game Player)**:
  - An agent interacts with an environment through trial and error.
  - Receives **Rewards ($+10$)** for good actions and **Penalties ($-5$)** for mistakes to learn an optimal policy.
- **Why It Matters**: Powers every modern recommendation engine, fraud detector, ranking algorithm, and LLM reward system.

---

## ⚙️ Layer 2: Deep Theory & Under-the-Hood Mechanics

```mermaid
flowchart TD
    subgraph ML_Optimization_Loop["Core Machine Learning Mathematical Optimization Cycle"]
        Data["1. Feature Matrix X in R^{N x D} + Target Vector y in R^N"] --> Forward["2. Hypothesis Function: y_hat = f(X; theta)"]
        Forward --> LossCompute["3. Compute Empirical Risk Loss: L(y, y_hat) + lambda * R(theta)"]
        LossCompute --> GradientCompute["4. Compute Analytical Gradients: nabla_theta L"]
        GradientCompute --> OptimizerStep["5. Optimizer Parameter Update: theta = theta - lr * Delta(theta)"]
        OptimizerStep -->|Iterate Epochs| Forward
    end
```

### 1. Mathematical Formulation of Learning
- **Empirical Risk Minimization (ERM)**:
  $$\theta^* = \arg\min_{\theta} \frac{1}{N} \sum_{i=1}^{N} \mathcal{L}(y_i, f(x_i; \theta)) + \lambda \mathcal{R}(\theta)$$
  - $\theta$: Model parameters (weights $W$, biases $b$).
  - $\mathcal{L}$: Loss function quantifying per-sample error.
  - $\mathcal{R}(\theta)$: Regularization penalty preventing overfitting.
  - $\lambda$: Regularization strength hyperparameter.

### 2. Loss Functions Taxonomy
- **Mean Squared Error (MSE - L2 Regression)**:
  - Equation: $\mathcal{L}_{\text{MSE}} = \frac{1}{N}\sum_{i=1}^N (y_i - \hat{y}_i)^2$
  - Behavior: Heavily penalizes large outliers; mathematically smooth and differentiable everywhere.
- **Mean Absolute Error (MAE - L1 Regression)**:
  - Equation: $\mathcal{L}_{\text{MAE}} = \frac{1}{N}\sum_{i=1}^N |y_i - \hat{y}_i|$
  - Behavior: Robust to extreme anomalies; gradient is constant $(\pm 1)$, non-differentiable at 0.
- **Binary Cross-Entropy (BCE / Log Loss)**:
  - Equation: $\mathcal{L}_{\text{BCE}} = -\frac{1}{N}\sum_{i=1}^N \left[ y_i \ln(\hat{y}_i) + (1 - y_i)\ln(1 - \hat{y}_i) \right]$
  - Behavior: Measures divergence between true Bernoulli distribution $y \in \{0, 1\}$ and predicted probability $\hat{y} \in (0, 1)$.
- **Categorical Cross-Entropy (Multi-Class)**:
  - Equation: $\mathcal{L}_{\text{CCE}} = -\sum_{k=1}^K y_k \log(\hat{y}_k)$ where $\hat{y}_k = \frac{e^{z_k}}{\sum_j e^{z_j}}$ (Softmax).
- **Focal Loss (Extreme Class Imbalance)**:
  - Equation: $\mathcal{L}_{\text{Focal}} = -\alpha_t (1 - p_t)^\gamma \log(p_t)$
  - Behavior: Dynamically down-weights easy examples ($\gamma \approx 2$), forcing the model to focus on hard, rare negative examples.

### 3. Optimization Engines (Gradient Descent Family)
- **Batch Gradient Descent**:
  - Update: $\theta_{t+1} = \theta_t - \eta \cdot \frac{1}{N} \nabla_\theta \sum \mathcal{L}_i$
  - Trait: Exact gradient, stable convergence, but computationally prohibitive on massive datasets.
- **Stochastic Gradient Descent (SGD)**:
  - Update: $\theta_{t+1} = \theta_t - \eta \cdot \nabla_\theta \mathcal{L}(x_i, y_i)$
  - Trait: Fast, noisy gradient steps that help escape shallow saddle points and local minima.
- **Mini-Batch SGD**:
  - Update: Evaluated over small chunks $B \in \{32, 64, 256, 512\}$. Optimal GPU matrix utilization.
- **Adam (Adaptive Moment Estimation - Kingma & Ba)**:
  - First Moment (Mean): $m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$
  - Second Moment (Uncentered Variance): $v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$
  - Bias Corrections: $\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}$
  - Parameter Update: $\theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{\hat{v}_t} + \epsilon} \hat{m}_t$

### 4. Bias-Variance Tradeoff & Regularization
- **Mathematical Decomposition of Expected Generalization Error**:
  $$\mathbb{E}[(y - \hat{f}(x))^2] = \text{Bias}[\hat{f}(x)]^2 + \text{Var}[\hat{f}(x)] + \sigma^2$$
  - **Bias**: Error from erroneous, oversimplified assumptions (Underfitting).
  - **Variance**: Error from extreme sensitivity to small fluctuations in training set (Overfitting).
  - **$\sigma^2$**: Irreducible noise in the true data-generating distribution.
- **L1 Regularization (Lasso)**:
  - Penalty: $\lambda \sum_{j=1}^D |w_j|$
  - Mechanics: Geometric diamond contour forces non-informative feature weights to exact zero (performs automated feature selection).
- **L2 Regularization (Ridge / Weight Decay)**:
  - Penalty: $\frac{1}{2} \lambda \sum_{j=1}^D w_j^2$
  - Mechanics: Spherical contour shrinks weights smoothly toward zero without eliminating them completely.

---

## 🏢 Layer 3: Real-Time Production Use Case & System Architecture

### Scenario: 10,000 RPS Real-Time Payment Fraud Scoring Engine (<30ms SLA)

```mermaid
sequenceDiagram
    autonumber
    actor Customer as Cardholder
    participant POS as Payment Gateway / POS Terminal
    participant Gateway as API Gateway (Go / Envoy)
    participant Redis as Feast Feature Store (Redis Cluster)
    participant Model as Triton Inference Server (XGBoost ONNX)
    participant Decision as Decision & Compliance Engine

    Customer->>POS: Swipes Card for $1,250 at High-End Jeweler
    POS->>Gateway: POST /v1/charge (CardID, MerchantID, Amount: $1250)
    Gateway->>Redis: MGET Features: [avg_spend_30d, tx_count_10m, geo_dist_home]
    Redis-->>Gateway: Return Vector: [avg_spend: $42.10, tx_count: 6, geo_dist: 820km]
    Gateway->>Model: Run Forward Pass with 42 Extracted Dense Features
    Model->>Model: Execute 500 Boosted Decision Trees (Latency: 2.1ms)
    Model-->>Gateway: Fraud Probability P(Fraud) = 0.942
    Gateway->>Decision: Evaluate Policy (P > 0.85 -> Step-Up Authentication)
    Decision-->>POS: HTTP 403: Challenge with Mobile Biometric Push Notification
    POS-->>Customer: "Please approve charge on your banking mobile app"
```

---

## 🛠️ Layer 4: Production Tech Stack & Practical Code

### Production Tech Stack
- **Core Algorithms**: `xgboost`, `lightgbm`, `catboost`, `scikit-learn`.
- **Feature Store**: `Feast`, `Tecton`, `Hopsworks`.
- **Experiment Tracking**: `MLflow`, `Weights & Biases (W&B)`.
- **Inference Serving**: `Triton Inference Server`, `ONNX Runtime`, `FastAPI`.

### Production Code: End-to-End XGBoost Pipeline with Early Stopping & MLflow

```python
import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
import xgboost as xgb

# 1. Initialize MLflow Experiment Tracking
mlflow.set_experiment("production_fraud_scoring")

with mlflow.start_run(run_name="xgboost_optimized_v1"):
    # 2. Generate Synthetic Dataset with 2% Class Imbalance
    np.random.seed(42)
    n_samples = 100_000
    
    df = pd.DataFrame({
        "tx_amount": np.random.exponential(scale=65.0, size=n_samples),
        "tx_velocity_1h": np.random.poisson(lam=2.5, size=n_samples),
        "dist_from_home_km": np.random.exponential(scale=15.0, size=n_samples),
        "is_foreign": np.random.binomial(n=1, p=0.04, size=n_samples),
        "is_fraud": np.random.binomial(n=1, p=0.02, size=n_samples)
    })

    X = df.drop(columns=["is_fraud"])
    y = df["is_fraud"]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 3. Calculate Class Imbalance Weight
    scale_pos_weight = (len(y_train) - sum(y_train)) / sum(y_train)
    
    params = {
        "objective": "binary:logistic",
        "eval_metric": "aucpr",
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

    # 6. Log Artifact
    mlflow.xgboost.log_model(model, artifact_path="model")
```

---

## 🚨 Layer 5: Edge Cases, Failure Modes & Staff-Level War Stories

- **Data Leakage via Global Transformations**:
  - *Symptom*: Model scores 99.8% PR-AUC in offline test, collapses to 45% in production.
  - *Root Cause*: Fitting `StandardScaler` or computing target encodings on full dataset before train/test split.
  - *Staff-Level Fix*: Enforce `sklearn.pipeline.Pipeline` or strict temporal splits where transformations fit strictly on training splits.
- **Concept Drift & Covariate Shift**:
  - *Symptom*: Massive surge in false positive declines during Black Friday sales events.
  - *Root Cause*: Input feature distribution $P(X)$ changes dramatically while $P(Y|X)$ remains constant.
  - *Staff-Level Fix*: Deploy real-time Population Stability Index (PSI) and Kolmogorov-Smirnov (KS) test alerts via EvidentlyAI to trigger automated retraining.
- **Accuracy Paradox on Imbalanced Datasets**:
  - *Symptom*: An engineer reports 99% accuracy on a fraud model with 1% fraud occurrence.
  - *Root Cause*: A naive dummy model predicting "Always Non-Fraud" achieves 99% accuracy while catching 0% of fraud.
  - *Staff-Level Fix*: Ban raw Accuracy for imbalanced problems; mandate **PR-AUC (Precision-Recall AUC)**, **Expected Cost Matrix**, and **F1-Score**.
