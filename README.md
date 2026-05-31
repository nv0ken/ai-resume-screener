# AI Resume Screener

Semantic resume screening using sentence transformers. Unlike keyword-matching tools, this model understands **meaning** — so "built distributed systems" matches "microservices experience" even without exact word overlap.

## Why this is interesting

Most resume screening tools are glorified `grep`. This one:
- Encodes both resume and job description into a shared semantic vector space
- Computes cosine similarity to score conceptual alignment
- Identifies missing keywords that are likely to matter to a recruiter
- Supports batch screening to rank a folder of resumes

Built on `sentence-transformers` with the `all-MiniLM-L6-v2` model (fast, runs locally, no API key needed).

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/ai-resume-screener
cd ai-resume-screener
pip install -r requirements.txt
```

## Usage

**Screen a single resume:**
```bash
python src/screener.py --resume data/sample_resume.txt --jd data/sample_jd.txt
```

**Screen a folder of resumes and save results:**
```bash
python src/screener.py --batch data/resumes/ --jd data/sample_jd.txt --output results.json
```

**Output example:**
```
File:              alex_chen.txt
Score:             82.4/100
Semantic sim:      0.8241
Keyword matches:   47
Missing keywords:  observability, grafana, grpc, pubsub
Recommendation:    Strong match — consider moving to phone screen.
```

## Project structure

```
01_resume_screener/
├── src/
│   └── screener.py       # Core logic
├── data/
│   ├── sample_jd.txt     # Example job description
│   └── sample_resume.txt # Example resume
├── requirements.txt
└── README.md
```

## Extending this

- Add a FastAPI wrapper to make it a REST endpoint
- Fine-tune the model on domain-specific resume/JD pairs
- Add a Streamlit UI for non-technical HR users
- Integrate with ATS platforms via webhook

## Tech stack

| Component | Library |
|---|---|
| Semantic embeddings | `sentence-transformers` |
| PDF parsing | `PyPDF2` |
| Similarity scoring | `torch` + cosine similarity |
