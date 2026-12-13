# K-Slayers ML Task Board

**Current stage:** **Stages 1–7 COMPLETE** (`29/29` pytest QA passed; live dashboard & Stage 5 Random Forest integrated)  
**ML lead:** Sharath | **Architecture/integration lead:** Samarth | **Central coordinator:** Antigravity (Master Agent)

## Stage gates

| Stage | Status | Gate |
|---|---|---|
| 1. Environment and architecture | **DONE** | Approved definition and locked decisions in `docs/01_ml_architecture.md`. |
| 2. Telemetry and dataset | **DONE** | 60-run simulator dataset (`32,490` rows, `20` textbook features) + 2 real GitHub hardware WSN datasets (`125,695` real points). |
| 3. ML development | **DONE** | Random Forest + Calibrated RF + Logistic Regression + WMEWMA/Threshold baselines trained & saved in `models/`. |
| 4. Evaluation | **DONE** | Held-out simulator + real IoT-Lab + real Industrial WSN evaluations & 5 plots in `results/`. |
| 5. Integration | **DONE** | `ml/predictor.py` wired cleanly into `sim/engine.py`, `server.py`, and `static/` dashboard (`sim/ml_engine.py` preserved untouched). |
| 6. Final testing | **DONE** | `python -m pytest tests/ -v --basetemp .pytest-tmp -p no:cacheprovider` → **29 passed in 25.31s**. |
| 7. Demonstration readiness | **DONE** | `python server.py` launches 17-node Substation mesh + Stage 5 RF + real-world charts in `ML & TinyML Lab` tab. |
