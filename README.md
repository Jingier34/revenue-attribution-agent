# LLM Agent for Automated Revenue Attribution Analysis

> An LLM-powered analytics agent that automates end-to-end revenue attribution analysis using natural language queries, machine learning models, and structured report generation.

---

## Overview

This project implements a multi-step agentic pipeline that interprets natural language business questions and automatically performs revenue attribution analysis — from data querying and feature engineering to model training, SHAP decomposition, and executive-ready report generation.

**Timeline:** Mar 2025 – Jun 2025

---

## Architecture

```
User Query (Natural Language)
        │
        ▼
┌───────────────┐
│    Planner    │  ← Identifies target metric & relevant features via LLM
└───────┬───────┘
        │
        ▼
┌────────────────────┐
│  Model Executor    │  ← Runs Linear Regression / XGBoost + SHAP
└────────┬───────────┘
         │
         ▼
┌─────────────────────┐
│  Insight Generator  │  ← Produces structured, executive-ready reports
└─────────────────────┘
```

---

## Features

- **Natural Language Interface** — Accepts business queries and dynamically identifies target metrics and explanatory variables
- **Dual Modeling** — Linear Regression for interpretability + XGBoost for non-linear driver capture
- **SHAP Integration** — Decomposes revenue drivers at global and monthly levels
- **Temporal Validation** — Rolling time-based train/test splits for realistic backtesting
- **Robustness Evaluation** — Bootstrap resampling to validate attribution stability
- **Automated Reporting** — End-to-end pipeline from raw query to structured report

---

## Tech Stack

| Layer | Tools |
|---|---|
| LLM / Agent | OpenAI API (function calling) |
| ML Models | `scikit-learn`, `xgboost` |
| Explainability | `shap` |
| Data Processing | `pandas`, `numpy` |
| Reporting | `jinja2` / Markdown templates |

---

## Project Structure

```
revenue-attribution-agent/
├── agent/
│   ├── planner.py          # LLM-based query parsing & variable selection
│   ├── executor.py         # Model training, SHAP analysis, backtesting
│   └── reporter.py         # Insight generation & report formatting
├── models/
│   ├── linear.py           # Linear regression with rolling splits
│   └── xgboost_model.py    # XGBoost training pipeline
├── utils/
│   ├── preprocessing.py    # Feature engineering & data cleaning
│   └── evaluation.py       # Bootstrap resampling & backtest metrics
├── prompts/
│   └── system_prompt.txt   # LLM system prompt for the planner agent
├── examples/
│   └── sample_query.py     # Example end-to-end run
├── requirements.txt
└── README.md
```

---

## Quickstart

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/revenue-attribution-agent.git
cd revenue-attribution-agent

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set your OpenAI API key
export OPENAI_API_KEY=your_key_here

# 4. Run an example query
python examples/sample_query.py
```

---

## Example Query

```python
query = "What drove the decline in North America revenue in Q1 2025?"

result = agent.run(query)
print(result.report)
```

**Sample Output:**
```
Revenue Attribution Report — North America, Q1 2025
─────────────────────────────────────────────────────
Top Drivers (SHAP):
  1. Pricing changes         → -$2.3M  (38%)
  2. Volume decline (SMB)    → -$1.8M  (29%)
  3. FX headwinds            → -$1.1M  (18%)
  4. Product mix shift       → -$0.6M  (10%)

Model: XGBoost | R² = 0.91 | Backtest MAE = $0.4M
Bootstrap CI (95%): [-$5.4M, -$5.0M]
```

---

## Methodology

### 1. Planner
The LLM parses the input query using function-calling APIs to extract:
- Target metric (e.g., `NA_revenue`)
- Candidate explanatory variables (e.g., pricing, volume, FX)
- Time scope (e.g., monthly, Q1 2025)

### 2. Model Executor
- Applies rolling time-based splits to prevent data leakage
- Trains both Linear Regression and XGBoost models
- Computes SHAP values for global and monthly-level attribution
- Runs bootstrap resampling (n=1000) to assess driver stability

### 3. Insight Generator
- Ranks drivers by absolute SHAP contribution
- Formats findings into a structured Markdown/HTML report
- Flags drivers with high variance across bootstrap samples

---

## Results

- Reduced manual revenue analysis time significantly by automating data querying, modeling, and reporting workflows
- Achieved reliable attribution with rolling backtest validation across multiple business units and time horizons

---

## License

MIT License