"""
Generate English reference translations for French e-commerce queries using Gemini.

Prerequisites:
  pip install google-generativeai pandas

Usage:
  export GEMINI_API_KEY=your_key_here
  python generate_references.py
"""

import google.generativeai as genai
import os
import json
import pandas as pd

# 1. Setup API Key
os.environ["GEMINI_API_KEY"] = "YOUR_ACTUAL_API_KEY_HERE"
genai.configure(api_key=os.environ["GEMINI_API_KEY"])

# 2. Initialize the Gemini 3 Pro model
model = genai.GenerativeModel("gemini-3-pro")

BATCH_SIZE = 70  # 70 queries per call (140 total = 2 calls)

PROMPT_TEMPLATE = """You are translating Canadian French e-commerce search queries into English.

Rules:
- Translate each query into the English search term a customer would use on an English e-commerce site
- PRESERVE brand names exactly as-is: "bonne maman", "caprice des dieux", "maille", "liberté", "axe", "brut", "nerf", "petit bateau", "maison jules", etc.
- Apply cultural adaptation: "vendredi fou" = "black friday", "action de grâce" = "thanksgiving", "cyberlundi" = "cyber monday"
- Use standard North American product terms: "compote" = "applesauce", "espadrilles" = "sneakers", "casse tête" = "puzzle"
- Output should be lowercase search keywords, not full sentences

Queries to translate:
{queries}

Respond with ONLY a JSON array of objects, one per query, in order:
[{{"id": 1, "french": "<original>", "english": "<translation>"}}]"""


def translate_batch(queries, start_id):
    numbered = "\n".join(f"{start_id + i}. {q}" for i, q in enumerate(queries))
    prompt = PROMPT_TEMPLATE.format(queries=numbered)
    response = model.generate_content(prompt)
    text = response.text
    start = text.index("[")
    end = text.rindex("]") + 1
    return json.loads(text[start:end])


def main():
    df = pd.read_csv("fr_query_dataset.tsv", sep="\t")
    queries = df["raw_query"].tolist()
    print(f"Loaded {len(queries)} queries")

    all_results = []
    for i in range(0, len(queries), BATCH_SIZE):
        batch = queries[i:i + BATCH_SIZE]
        print(f"Translating queries {i + 1}-{i + len(batch)}...")
        results = translate_batch(batch, start_id=i + 1)
        all_results.extend(results)

    references = [r["english"] for r in all_results]

    out_df = pd.DataFrame({"french_query": queries, "reference": references})
    out_df.to_csv("reference_translations.tsv", sep="\t", index=False)
    print(f"Saved {len(references)} references to reference_translations.tsv")


if __name__ == "__main__":
    main()