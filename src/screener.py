"""
Resume Screener — uses sentence-transformers to score resumes against a job description.
Semantic similarity matching, not just keyword matching.
"""

import os
import json
import argparse
from pathlib import Path
from typing import Optional

import numpy as np
from sentence_transformers import SentenceTransformer, util
import PyPDF2


MODEL_NAME = "all-MiniLM-L6-v2"


def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract raw text from a PDF resume."""
    text = []
    with open(pdf_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            text.append(page.extract_text() or "")
    return "\n".join(text)


def load_resume(path: str) -> str:
    """Load resume from .txt or .pdf."""
    p = Path(path)
    if p.suffix.lower() == ".pdf":
        return extract_text_from_pdf(path)
    return p.read_text(encoding="utf-8")


def score_resume(
    resume_text: str,
    job_description: str,
    model: SentenceTransformer,
    section_weights: Optional[dict] = None,
) -> dict:
    """
    Score a resume against a job description.

    Returns a dict with:
        - overall_score (0-100)
        - semantic_score (cosine similarity)
        - matched_keywords
        - missing_keywords
        - recommendation
    """
    # Encode both texts
    resume_emb = model.encode(resume_text, convert_to_tensor=True)
    jd_emb = model.encode(job_description, convert_to_tensor=True)

    similarity = float(util.cos_sim(resume_emb, jd_emb)[0][0])
    score = round(similarity * 100, 2)

    # Keyword extraction (simple heuristic — split on common separators)
    def extract_keywords(text: str) -> set:
        import re
        words = re.findall(r'\b[a-zA-Z][a-zA-Z+#.]{2,}\b', text.lower())
        stopwords = {
            "and", "the", "for", "with", "this", "that", "are", "have",
            "you", "will", "our", "your", "their", "from", "has", "can",
            "they", "able", "also", "about", "must", "should", "would",
        }
        return {w for w in words if w not in stopwords}

    jd_keywords = extract_keywords(job_description)
    resume_keywords = extract_keywords(resume_text)

    matched = jd_keywords & resume_keywords
    missing = jd_keywords - resume_keywords

    # Top 10 most distinctive missing keywords (longer = more specific)
    top_missing = sorted(missing, key=len, reverse=True)[:10]

    if score >= 75:
        recommendation = "Strong match — consider moving to phone screen."
    elif score >= 55:
        recommendation = "Moderate match — worth a closer look."
    else:
        recommendation = "Weak match — likely not a fit for this role."

    return {
        "overall_score": score,
        "semantic_similarity": round(similarity, 4),
        "matched_keywords_count": len(matched),
        "top_missing_keywords": top_missing,
        "recommendation": recommendation,
    }


def batch_screen(resumes_dir: str, job_description: str, model: SentenceTransformer) -> list:
    """Score all resumes in a directory and return ranked results."""
    results = []
    resumes_path = Path(resumes_dir)
    files = list(resumes_path.glob("*.txt")) + list(resumes_path.glob("*.pdf"))

    if not files:
        print(f"No .txt or .pdf files found in {resumes_dir}")
        return []

    print(f"Screening {len(files)} resume(s)...\n")
    for f in files:
        try:
            text = load_resume(str(f))
            result = score_resume(text, job_description, model)
            result["file"] = f.name
            results.append(result)
        except Exception as e:
            print(f"  [error] {f.name}: {e}")

    results.sort(key=lambda x: x["overall_score"], reverse=True)
    return results


def main():
    parser = argparse.ArgumentParser(description="AI Resume Screener")
    parser.add_argument("--resume", type=str, help="Path to a single resume (.txt or .pdf)")
    parser.add_argument("--batch", type=str, help="Path to a directory of resumes")
    parser.add_argument("--jd", type=str, required=True, help="Path to job description .txt file")
    parser.add_argument("--output", type=str, default=None, help="Optional: save results to JSON file")
    args = parser.parse_args()

    print(f"Loading model: {MODEL_NAME} ...")
    model = SentenceTransformer(MODEL_NAME)

    jd_text = Path(args.jd).read_text(encoding="utf-8")

    if args.resume:
        resume_text = load_resume(args.resume)
        result = score_resume(resume_text, jd_text, model)
        result["file"] = Path(args.resume).name
        results = [result]
    elif args.batch:
        results = batch_screen(args.batch, jd_text, model)
    else:
        parser.error("Provide either --resume or --batch")

    print("\n=== RESULTS ===\n")
    for r in results:
        print(f"  File:              {r['file']}")
        print(f"  Score:             {r['overall_score']}/100")
        print(f"  Semantic sim:      {r['semantic_similarity']}")
        print(f"  Keyword matches:   {r['matched_keywords_count']}")
        print(f"  Missing keywords:  {', '.join(r['top_missing_keywords'])}")
        print(f"  Recommendation:    {r['recommendation']}")
        print()

    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
