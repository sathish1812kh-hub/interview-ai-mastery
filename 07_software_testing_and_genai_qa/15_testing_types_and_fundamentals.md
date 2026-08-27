# 15. Software Testing Fundamentals: Unit, Integration, E2E, UAT & Performance

---

## 🌟 Layer 1: The Intuition & Mental Model (ELI5)

- **The Big Picture**: A systematic engineering discipline designed to prove software works correctly, securely, and reliably under real-world traffic before shipping to paying customers.
- **The Aircraft Manufacturing Quality Protocol**:
  - **Unit Testing (Testing the Bolt)**: Testing a single fuel pressure sensor in isolation on a laboratory workbench to verify voltage output.
  - **Integration Testing (Testing the Pump Attached to the Engine)**: Bolting the sensor, fuel pump, and engine together on a test stand to verify they communicate via data bus.
  - **End-to-End / E2E Testing (The Full Flight Test)**: Test pilots fly the entire aircraft through simulated storms, takeoff, and landing to verify all 50,000 systems cooperate.
  - **UAT - User Acceptance Testing (Passenger Trial)**: Airline crew tests seat recline, Wi-Fi speed, and cabin lighting to verify business satisfaction.
  - **Smoke Testing (The Ignition Check)**: Turn the key—does the engine catch fire immediately? If yes, abort deployment.
  - **Sanity Testing (The Post-Fix Check)**: You patched the left wing flap; you test *only* the left wing flap to confirm the fix works.
- **Why It Matters**: Prevents catastrophic production outages, revenue losses, and security breaches.

---

## ⚙️ Layer 2: Deep Theory & Under-the-Hood Mechanics

```mermaid
flowchart TD
    subgraph TestingPyramid["The Modern Software Testing Pyramid"]
        E2E["1. End-to-End Tests (Playwright / Cypress)\n- Full user flows, UI, APIs, DBs\n- Highest Cost, Slowest, High Realism"]
        Integration["2. Integration Tests (Testcontainers / APIs)\n- Microservice boundaries, DB queries, Redis caches\n- Moderate Speed & Cost"]
        Unit["3. Unit Tests (PyTest / Jest)\n- Pure functions, algorithms, isolated classes\n- Blazing Fast (<5ms), Lowest Cost, 100% Coverage Target"]
        
        Unit --> Integration
        Integration --> E2E
    end

    subgraph TestDoubles["The 5 Types of Test Doubles (Gerard Meszaros Taxonomy)"]
        Dummy["1. Dummy: Object passed around but never executed (e.g. Empty UserContext)"]
        Stub["2. Stub: Returns canned hardcoded responses to method calls"]
        Spy["3. Spy: Records number of calls, timestamps, and passed arguments"]
        Mock["4. Mock: Pre-programmed with strict expectations of exact method call sequences"]
        Fake["5. Fake: Working lightweight implementation (e.g. In-Memory SQLite / Dict Cache)"]
    end
```

### 1. Comprehensive Testing Types Taxonomy
| Test Type | **Scope** | **Execution Speed** | **Target Failure Caught** |
| :--- | :--- | :--- | :--- |
| **Unit** | Single function / class in isolation | $<5\text{ms}$ | Null pointers, logic branch bugs, math errors |
| **Integration** | DB schema, Cache, API contracts | $50\text{ms} - 500\text{ms}$ | SQL syntax errors, schema drift, serializer bugs |
| **E2E (End-to-End)**| Full Browser UI $\to$ Backend $\to$ DB| $5\text{s} - 30\text{s}$ | Broken DOM selectors, CORS, state machine bugs |
| **Regression** | Complete existing test suite | $2\text{m} - 15\text{m}$ | New feature breaks historical working code |
| **Smoke** | Critical "Happy Path" only | $<1\text{m}$ | Broken deployment container, missing env vars |
| **Sanity** | Targeted recent bug fix | $<2\text{m}$ | Specific bug fix verification |
| **UAT** | Business workflow validation | Manual / Automated | Business requirements mismatch |
| **Chaos** | Random pod killing / Latency injection| Continuous | Split-brain clusters, cascading failover bugs |

### 2. Performance & Load Testing Key Metrics
- **Throughput (RPS)**: Requests Per Second handled without dropping packets.
- **Latency Percentiles**:
  - **p50 (Median)**: Typical user experience.
  - **p95 / p99**: The slowest 1% of users (identifies tail latency bottlenecks, GC pauses, database lock contention).
- **Error Rate SLA**: Percentage of non-2xx/3xx HTTP status codes ($<0.01\%\text{ target}$).

---

## 🏢 Layer 3: Real-Time Production Use Case & System Architecture

### Scenario: FinTech Payment Gateway CI/CD Automated Testing Quality Gates

```mermaid
sequenceDiagram
    autonumber
    actor Dev as Software Engineer
    participant GitHub as GitHub Pull Request
    participant CI as GitHub Actions Matrix Runner
    participant Unit as PyTest Unit Suite (3,000 tests)
    participant Testcontainers as PostgreSQL Testcontainers
    participant Staging as Staging Cluster (Playwright E2E)
    participant Prod as Production Kubernetes (Canary Deploy)

    Dev->>GitHub: Push Commit & Open PR: "Add ApplePay Payment Gateway"
    GitHub->>CI: Trigger Automated Testing Pipeline
    CI->>Unit: Run Unit Tests (Mocking Stripe API)
    Unit-->>CI: 3,000/3,000 Tests Passed in 14 seconds
    CI->>Testcontainers: Spin up Ephemeral PostgreSQL & Run DB Integration Suite
    Testcontainers-->>CI: All DB Migrations & Constraints Verified
    CI->>Staging: Deploy Ephemeral Environment & Run Playwright E2E Checkout
    Staging-->>CI: Full Checkout Flow Green
    CI-->>GitHub: All Checks Passed (Merge Permitted)
    GitHub->>Prod: Merge to Main -> 10% Canary Deploy + Automated Smoke Test
```

---

## 🛠️ Layer 4: Production Tech Stack & Practical Code

### Production Tech Stack
- **Unit & Integration**: `pytest` (Python), `jest` / `vitest` (TypeScript), `Testcontainers`.
- **E2E Testing**: `Playwright`, `Cypress`.
- **Load Testing**: `Locust`, `k6`.

### Production Code: PyTest Unit & Integration Suite with Mocking and Fixtures

```python
import pytest
from unittest.mock import MagicMock
from decimal import Decimal

# Target Domain Service
class PaymentProcessor:
    def __init__(self, gateway_client, audit_logger):
        self.gateway = gateway_client
        self.logger = audit_logger

    def charge_account(self, user_id: str, amount: Decimal) -> dict:
        if amount <= Decimal("0.00"):
            raise ValueError("Charge amount must be strictly positive.")
            
        response = self.gateway.charge(user_id=user_id, amount=float(amount))
        
        if response.get("status") == "SUCCESS":
            self.logger.record_event(user_id, amount, "APPROVED")
            return {"success": True, "transaction_id": response.get("tx_id")}
        else:
            self.logger.record_event(user_id, amount, "DECLINED")
            return {"success": False, "error": response.get("error_code")}

# --- Test Suite ---

@pytest.fixture
def mock_gateway():
    gateway = MagicMock()
    gateway.charge.return_value = {"status": "SUCCESS", "tx_id": "tx_9981"}
    return gateway

@pytest.fixture
def mock_logger():
    return MagicMock()

def test_charge_success_flow(mock_gateway, mock_logger):
    """Verify happy path charge processing and audit event recording."""
    processor = PaymentProcessor(mock_gateway, mock_logger)
    result = processor.charge_account("usr_42", Decimal("49.99"))
    
    assert result["success"] is True
    assert result["transaction_id"] == "tx_9981"
    mock_logger.record_event.assert_called_once_with("usr_42", Decimal("49.99"), "APPROVED")

def test_negative_amount_raises_error(mock_gateway, mock_logger):
    """Verify boundary condition: negative amounts raise ValueError."""
    processor = PaymentProcessor(mock_gateway, mock_logger)
    with pytest.raises(ValueError, match="Charge amount must be strictly positive"):
        processor.charge_account("usr_42", Decimal("-5.00"))
        
    mock_gateway.charge.assert_not_called()
```

---

## 🚨 Layer 5: Edge Cases, Failure Modes & Staff-Level War Stories

- **The Over-Mocking Trap (Passing Tests, Broken Production)**:
  - *Symptom*: All 2,000 unit tests pass in CI, but production deploys immediately crash with `KeyError: user_name`.
  - *Root Cause*: Over-mocking the database layer with hardcoded dicts that hid a database column rename (`user_name` $\to$ `username`).
  - *Staff-Level Fix*: Mandate **Contract Tests & Testcontainers** that run integration tests against real, ephemeral PostgreSQL Docker containers in CI.
- **Flaky Tests Destroying CI Trust**:
  - *Symptom*: Tests randomly fail 5% of the time due to `time.sleep(2)` network race conditions. Engineers start clicking "Re-run Job" until it turns green.
  - *Staff-Level Fix*: Ban arbitrary `sleep()` statements. Enforce deterministic **Explicit Polling Assertions** (`wait_for_condition(lambda: db.is_ready(), timeout=5)`).
- **Test Suite Slowdown & Pipeline Bloat**:
  - *Symptom*: CI build times grow from 3 minutes to 45 minutes, stalling developer pull requests.
  - *Staff-Level Fix*: Implement **Test Sharding across 8 parallel runners** and enable **Test Impact Analysis** (running only tests affected by git diff changes).
