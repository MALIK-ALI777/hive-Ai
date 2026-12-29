# EventHive AI — Multi-Agent Event Planner

An AI event planner where an Event Manager agent delegates in parallel to
Planning, Budget and Logistics agents, then validates everything into one
Pydantic-validated event plan.

**Live demo:** https://hive-ai-nine.vercel.app

## Stack

- Python, FastAPI (serverless API in `api/index.py`)
- Groq LLM API for the agents
- Pydantic for plan validation
- HTML/CSS/JavaScript frontend (`index.html`)
- Deployed on Vercel

## How it works

1. You describe the event (type, guests, budget, date).
2. The Event Manager agent splits the work between the Planning, Budget
   and Logistics agents, which run in parallel.
3. Their outputs are merged and validated into a single plan with
   timeline, budget breakdown and logistics checklist.

## Run locally

```bash
pip install -r requirements.txt
uvicorn api.index:app --reload
```

Set your Groq API key in a local `.env` file (never commit it).
