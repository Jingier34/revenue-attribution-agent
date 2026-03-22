"""
examples/sample_query.py
End-to-end example: natural language query → attribution report.
"""

import os
import pandas as pd
import numpy as np
import openai

from agent.planner import plan
from agent.executor import execute
from agent.reporter import generate_report

# ── Sample Data ──────────────────────────────────────────────────────────────
np.random.seed(42)
n = 24  # 24 months of data

dates = pd.date_range("2023-01-01", periods=n, freq="MS")
df = pd.DataFrame({
    "date": dates,
    "NA_revenue": 10 + np.cumsum(np.random.randn(n) * 0.5),
    "pricing":    np.random.randn(n),
    "volume":     np.random.randn(n),
    "fx_rate":    np.random.randn(n),
    "marketing_spend": np.random.randn(n),
}).set_index("date")

# ── Run Agent ─────────────────────────────────────────────────────────────────
client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])

query = "What drove the decline in North America revenue in Q1 2025?"
print(f"Query: {query}\n")

task = plan(query, client)
print(f"Parsed Task: {task}\n")

results = execute(df, task)
report = generate_report(task, results)

print(report)