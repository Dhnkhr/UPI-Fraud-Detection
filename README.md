# 144_Hz Copilot 🛡️⚡

**A Sub-10ms UPI Fraud Detection System for High-Frequency Financial Environments.**

The 144_Hz Copilot is a state-of-the-art, real-time UPI (Unified Payments Interface) fraud detection engine. Designed to operate within a strict **<10ms latency budget**, it ensures that legitimate transactions are processed seamlessly while fraudulent attempts are blocked instantaneously—before the money leaves the account.

![Dashboard Preview](dashboard/public/favicon.ico) *(Replace with actual screenshot)*

## 🌟 Key Features

### 1. Zero-Latency In-Memory Feature Store
Traditional fraud systems query SQL databases (50-200ms) to fetch a user's transaction history, which drops transactions in high-throughput UPI environments. 
* We implemented an **In-Memory Feature Store** (using `O(1)` dict lookups, simulating Redis/Aerospike) that retrieves stateful features like `historical_avg_amount`, `txn_velocity`, and `device_change` in **<0.5ms**.

### 2. 3-Layer Machine Learning Ensemble
Transactions are evaluated through a highly optimized, hierarchical scoring pipeline:
1. **Rule Engine:** Immediate $O(1)$ checks against blacklists and static heuristic thresholds. (Short-circuits if triggered).
2. **Isolation Forest:** Unsupervised anomaly detection that flags unusual behavioral deviations from a user's normal spending pattern.
3. **XGBoost:** Supervised tree-based model trained on synthetic UPI datasets to classify complex, multi-variable fraud vectors.

### 3. Asynchronous LLM Explainer (Multilingual)
When a transaction is blocked, the system does not just return a boolean. It uses an **asynchronous LLM pipeline** to generate a human-readable explanation of *why* the transaction was stopped (e.g., "Aapka transaction rok diya gaya kyunki..."). Because this runs asynchronously, it **does not block** the critical payment path.

### 4. Real-Time WebSocket Dashboard
A sleek, modern React dashboard that consumes a WebSocket stream from the FastAPI backend to render:
* Live transaction feeds.
* Component-level latency breakdowns (Feature Store vs. IF vs. XGBoost).
* Dynamic Risk Score speedometer.
* Live LLM explanations.

### 5. WhatsApp Alert Integration
Automated, fire-and-forget background tasks that instantly notify the user via WhatsApp when a suspicious transaction is detected on their account.

---

## 🏗️ Architecture & Latency Breakdown

The entire synchronous scoring path is designed to complete in under 10 milliseconds.

| Component | Technology | Target Latency |
| :--- | :--- | :--- |
| **Feature Store** | In-Memory / Python Dict | `~0.2ms` |
| **Rule Engine** | Python Heuristics | `~0.1ms` |
| **IsolationForest** | Scikit-Learn | `~4.0ms` |
| **XGBoost** | xgboost | `~1.5ms` |
| **Total Sync Time** | **FastAPI** | **~5.8ms** |

*(Note: First-transaction "cold start" penalties may apply during the first few requests until the CPU cache warms up).*

---

## 🚀 Getting Started

### Prerequisites
* Python 3.9+
* Node.js 18+

### 1. Backend Setup (FastAPI)
```bash
# Navigate to the project root
cd Project

# Install Python dependencies
pip install -r requirements.txt

# Start the FastAPI server (runs on port 8000)
python -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```
*Note: The backend will automatically load the models into memory and seed the Feature Store from the synthetic dataset upon startup.*

### 2. Frontend Setup (React/Vite)
```bash
# Open a new terminal and navigate to the dashboard folder
cd Project/dashboard

# Install Node dependencies
npm install

# Start the Vite development server
npm run dev
```
The dashboard will be available at `http://localhost:5173`.

---

## 📂 Project Structure

```text
📦 Project
 ┣ 📂 dashboard          # React (Vite) frontend application
 ┣ 📂 data               # Synthetic transaction datasets & blacklists
 ┣ 📂 models             # Pre-trained ML models (XGBoost, IsolationForest)
 ┣ 📂 services           # Core business logic
 ┃ ┣ 📜 explainer.py     # LLM integration for multilingual explanations
 ┃ ┣ 📜 feature_eng.py   # Real-time feature extraction pipeline
 ┃ ┣ 📜 feature_store.py # O(1) in-memory stateful feature cache
 ┃ ┣ 📜 scorer.py        # Ensemble logic (Rule -> IF -> XGB)
 ┃ ┗ 📜 whatsapp.py      # Async alert notifications
 ┣ 📜 config.py          # Global thresholds and configuration
 ┣ 📜 generate_data.py   # Script to generate synthetic UPI datasets
 ┣ 📜 main.py            # FastAPI application & WebSocket router
 ┣ 📜 startup.py         # Application lifespan, model loading & warmup
 ┗ 📜 train.py           # Training pipeline for the ML models
```

---

## 🧪 Testing the System

You can test the system directly through the Dashboard UI:
1. Click **✅ Normal Txn** to simulate a legitimate transfer.
2. Click **🚨 Suspicious** to simulate an anomaly (triggers IF/XGBoost).
3. Click **🔴 Blacklisted VPA** to simulate a known fraudster (triggers Rule Engine short-circuit).

Alternatively, use `curl`:
```bash
curl -X POST http://localhost:8000/transaction \
     -H "Content-Type: application/json" \
     -d '{"vpa": "test@ybl", "amount": 5000, "hour_of_day": 2, "is_new_vpa": 1, "location_mismatch": 1, "vpa_age_days": 10}'
```

---

*Built for the Hackathon — Ensuring trust and safety in digital payments without compromising speed.*
