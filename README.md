# Figma Product Data Science POC — Metrics, Experimentation, Forecasting

This project demonstrates how I approach an end-to-end product data science problem: defining trusted metrics, running an experiment with a clear decision framework, and connecting product usage to revenue forecasting.

It simulates a collaboration product similar to Figma where activation and collaboration drive seat expansion and monetization.

---

## Key outputs

![DAU](outputs/plots/dau.png)

![Revenue](outputs/plots/revenue.png)

![Revenue Forecast](outputs/plots/revenue_forecast.png)

---

## What this project shows

- Metric definition and ownership through a governed KPI layer  
- A/B experiment design with CUPED and decision framing  
- Product → revenue linkage via seat expansion  
- Short-term revenue forecasting for planning  
- Reproducible, self-serve data workflow  

---

## Product framing

Users join teams, create files, collaborate, and convert to paid seats.

**Core question:**  
How do activation and collaboration translate into revenue growth?

---

## North star

**Weekly Active Teams (collaboration-driven)**

### Product health
- DAU  
- 7-day activation rate  
- Collaboration rate per active user  
- WAU / DAU  

### Monetization
- Paid conversion rate  
- Seats per active team  
- Seat revenue  
- Revenue per active team  

Metric definitions live in:

- `kpi_registry.yaml`
- `src/metrics.py`

---

## Experiment

Simulated feature: improved onboarding for new users.

**Hypothesis:**  
Increasing early file creation and sharing improves activation and downstream monetization.

### Run

```bash
python run_experiment.py --metric activation_7d --seed 7
