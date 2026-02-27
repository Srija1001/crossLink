# CrossLink Intelligence
## AI-Powered Cross-Platform Identity Correlation Engine

---

## Quick Start

```bash
pip install -r requirements.txt
python app.py
# Open → http://localhost:8000
```

## What It Does

CrossLink Intelligence is an AI agent that autonomously correlates fragmented digital identities across platforms using:
- **ReAct Agent** — 5-tool reasoning loop (Reason → Act → Observe → Conclude)
- **Fuzzy string matching** on usernames and email local-parts
- **TF-IDF cosine similarity** on bio text
- **NetworkX graph clustering** for identity networks
- **Risk scoring** based on cross-platform presence

## Agent Tools
1. `username_scan` — fuzzy match usernames across all profiles
2. `email_correlate` — detect shared email local-parts
3. `bio_semantic` — TF-IDF cosine similarity on bios
4. `graph_lookup` — query identity graph structure
5. `confidence_compute` — weighted pairwise scoring

## API Endpoints
- `GET /api/stats` — system stats
- `GET /api/search?q=...` — live search
- `GET /api/cluster/{id}` — cluster detail
- `GET /api/graph` — full identity graph
- `GET /api/agent/{cluster_id}?q=...` — **AI agent reasoning**

## Results
- Precision: **100%** | Recall: **44.7%** | F1: **61.8%** | Accuracy: **98.3%**
