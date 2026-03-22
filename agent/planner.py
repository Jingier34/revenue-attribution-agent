
"""
agent/planner.py
LLM-based planner: parses natural language query and selects target metric + features.
"""

import json
import openai

SYSTEM_PROMPT = """
You are a revenue analytics planning agent. Given a natural language business query,
extract the following in JSON format:
- target_metric: the revenue metric to analyze (e.g., "NA_revenue")
- features: list of relevant explanatory variables (e.g., ["pricing", "volume", "fx_rate"])
- time_scope: time granularity and range (e.g., {"granularity": "monthly", "period": "Q1 2025"})

Respond ONLY with valid JSON. No explanation.
"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "define_attribution_task",
            "description": "Define the revenue attribution task from a business query",
            "parameters": {
                "type": "object",
                "properties": {
                    "target_metric": {"type": "string"},
                    "features": {"type": "array", "items": {"type": "string"}},
                    "time_scope": {
                        "type": "object",
                        "properties": {
                            "granularity": {"type": "string"},
                            "period": {"type": "string"}
                        }
                    }
                },
                "required": ["target_metric", "features", "time_scope"]
            }
        }
    }
]


def plan(query: str, client: openai.OpenAI) -> dict:
    """Parse a natural language query into a structured attribution task."""
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": query}
        ],
        tools=TOOLS,
        tool_choice={"type": "function", "function": {"name": "define_attribution_task"}}
    )
    args = response.choices[0].message.tool_calls[0].function.arguments
    return json.loads(args)