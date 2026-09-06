# AI-Powered Career Intelligence Platform (CareerCast)

**Milestone 1–4** — Resume/skills → career prediction → ranking → skill-gap → API/CI → package & tests

## Quick start (web)
```bash
pip install -r requirements.txt
python app.py
# http://127.0.0.1:5000
```

## FastAPI
```bash
uvicorn api.main:app --reload --port 8000
# docs: http://127.0.0.1:8000/docs
```

## Streamlit review UI
```bash
streamlit run streamlit_app/app.py
```

## CLI / library
```bash
pip install -e .
careercast predict --skills "Python, SQL, Docker"
careercast gap --skills "Python, SQL" --career "Data Analyst"
```

## Tests & CI
```bash
pytest -q tests/
python scripts/accuracy_gate.py
```

## Docs
- [API Reference](docs/API_REFERENCE.md)
- [Model Card](docs/MODEL_CARD.md)
- [Dataset Card](docs/DATASET_CARD.md)

## Deploy (Render)
- Runtime: Python (`runtime.txt`)
- Start: `gunicorn app:app` (Procfile)
- Push to GitHub → Manual Deploy
