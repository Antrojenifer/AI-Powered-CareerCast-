# CareerCast API Reference (Milestone 3–4)

Base URL (local): `http://127.0.0.1:8000`

## Endpoints

### `GET /health`
Service health check.

**Response**
```json
{"status": "ok", "service": "CareerCast FastAPI", "milestone": "3-4"}
```

### `POST /predict`
Predict primary career and Top-K list.

**Body**
```json
{"skills": "Python, SQL, Pandas", "degree": "B.Tech", "experience": 1.0}
```

### `POST /recommend`
Top-K career recommendations with confidence / skill alignment.

### `POST /gap-report`
Skill-gap analysis + learning roadmap for the predicted career.

## Run locally
```bash
uvicorn api.main:app --reload --port 8000
```

## CLI
```bash
pip install -e .
careercast version
careercast predict --skills "Python, SQL, ML"
careercast gap --skills "Python, SQL" --career "Data Analyst"
```
