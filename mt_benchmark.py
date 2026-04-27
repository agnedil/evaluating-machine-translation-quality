"""
Benchmark Machine Translation Models for E-Commerce Search
Compares Helsinki-NLP/opus-mt-fr-en and alirezamsh/small100 on French-to-English
e-commerce query translation.

Metrics (chosen for short, keyword-style queries):
  - LLM-as-Judge (primary) — handles terminology, cultural adaptation, multiple valid translations
  - COMET-QE (reference-free) — judges translation quality without reference bias
  - COMET (reference-based) — neural metric, more robust than surface metrics
  - BERTScore — embedding similarity handles synonyms well
  - chrF++ — best surface metric for short text
"""

import pandas as pd
import json
import os
from transformers import MarianMTModel, MarianTokenizer, M2M100ForConditionalGeneration
from tokenization_small100 import SMALL100Tokenizer

# ── 1. Load data ──────────────────────────────────────────────────────────────
df = pd.read_csv("fr_query_dataset.tsv", sep="\t")
queries = df["raw_query"].tolist()
print(f"Loaded {len(queries)} queries")

# ── 2. Load models ───────────────────────────────────────────────────────────
print("Loading Helsinki-NLP/opus-mt-fr-en...")
marian_tok = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-fr-en")
marian_model = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-fr-en")

print("Loading alirezamsh/small100...")
sm100_tok = SMALL100Tokenizer.from_pretrained("alirezamsh/small100")
sm100_tok.tgt_lang = "en"
sm100_model = M2M100ForConditionalGeneration.from_pretrained("alirezamsh/small100")

# ── 3. Translate ──────────────────────────────────────────────────────────────
def translate_batch(texts, tokenizer, model, batch_size=32):
    results = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True)
        outputs = model.generate(**inputs, max_new_tokens=64)
        results.extend(tokenizer.batch_decode(outputs, skip_special_tokens=True))
    return results

print("Translating with opus-mt-fr-en...")
opus_translations = translate_batch(queries, marian_tok, marian_model)

print("Translating with small100...")
sm100_translations = translate_batch(queries, sm100_tok, sm100_model)

# ── 4. Reference translations ────────────────────────────────────────────────
ref_df = pd.read_csv("reference_translations.tsv", sep="\t")
references = ref_df["reference"].tolist()
assert len(references) == len(queries), f"Reference count {len(references)} != query count {len(queries)}"

# ── 5. Metrics ────────────────────────────────────────────────────────────────

# --- 5a. chrF++ ---
import sacrebleu
print("\nComputing chrF++...")
opus_chrf = sacrebleu.corpus_chrf(opus_translations, [references], word_order=2)
sm100_chrf = sacrebleu.corpus_chrf(sm100_translations, [references], word_order=2)

opus_sent_chrf = [sacrebleu.sentence_chrf(h, [r], word_order=2).score for h, r in zip(opus_translations, references)]
sm100_sent_chrf = [sacrebleu.sentence_chrf(h, [r], word_order=2).score for h, r in zip(sm100_translations, references)]

# --- 5b. BERTScore ---
from bert_score import score as bert_score_fn
print("Computing BERTScore...")
_, _, opus_bertscore_f1 = bert_score_fn(opus_translations, references, lang="en", verbose=False)
_, _, sm100_bertscore_f1 = bert_score_fn(sm100_translations, references, lang="en", verbose=False)

opus_bertscore_list = opus_bertscore_f1.tolist()
sm100_bertscore_list = sm100_bertscore_f1.tolist()

# --- 5c. COMET (reference-based) ---
from comet import download_model, load_from_checkpoint
print("Computing COMET (wmt22-comet-da)...")
comet_path = download_model("Unbabel/wmt22-comet-da")
comet_model = load_from_checkpoint(comet_path)

comet_opus_data = [{"src": s, "mt": h, "ref": r} for s, h, r in zip(queries, opus_translations, references)]
comet_sm100_data = [{"src": s, "mt": h, "ref": r} for s, h, r in zip(queries, sm100_translations, references)]

opus_comet_out = comet_model.predict(comet_opus_data, batch_size=32, gpus=0, num_workers=1)
sm100_comet_out = comet_model.predict(comet_sm100_data, batch_size=32, gpus=0, num_workers=1)

# --- 5d. COMET-QE (reference-free) ---
print("Computing COMET-QE (wmt22-cometkiwi-da)...")
qe_path = download_model("Unbabel/wmt22-cometkiwi-da")
qe_model = load_from_checkpoint(qe_path)

qe_opus_data = [{"src": s, "mt": h} for s, h in zip(queries, opus_translations)]
qe_sm100_data = [{"src": s, "mt": h} for s, h in zip(queries, sm100_translations)]

opus_qe_out = qe_model.predict(qe_opus_data, batch_size=32, gpus=0, num_workers=1)
sm100_qe_out = qe_model.predict(qe_sm100_data, batch_size=32, gpus=0, num_workers=1)

# --- 5e. LLM-as-Judge ---
print("Loading LLM-as-Judge scores...")
import re

def load_llm_scores(batch0_file, batch1_file):
    scores, explanations = [], []
    for f in [batch0_file, batch1_file]:
        with open(f) as fh:
            batch = json.load(fh)
        for item in batch:
            scores.append(item["score"])
            explanations.append(item["explanation"])
    return scores, explanations

opus_llm_scores, opus_llm_explanations = load_llm_scores(
    "llm_judge_opus_batch0_result.json", "llm_judge_opus_batch1_result.json")
sm100_llm_scores, sm100_llm_explanations = load_llm_scores(
    "llm_judge_sm100_batch0_result.json", "llm_judge_sm100_batch1_result.json")

# ── 6. Aggregate & Output ────────────────────────────────────────────────────

# Build results dataframe
results_df = pd.DataFrame({
    "french_query": queries,
    "reference": references,
    "opus_mt_fr_en": opus_translations,
    "small100": sm100_translations,
    "opus_chrf++": opus_sent_chrf,
    "sm100_chrf++": sm100_sent_chrf,
    "opus_bertscore": opus_bertscore_list,
    "sm100_bertscore": sm100_bertscore_list,
    "opus_comet": opus_comet_out.scores,
    "sm100_comet": sm100_comet_out.scores,
    "opus_comet_qe": opus_qe_out.scores,
    "sm100_comet_qe": sm100_qe_out.scores,
    "opus_llm_score": opus_llm_scores,
    "sm100_llm_score": sm100_llm_scores,
    "opus_llm_explanation": opus_llm_explanations,
    "sm100_llm_explanation": sm100_llm_explanations,
})
results_df.to_csv("translation_results.tsv", sep="\t", index=False)

# Compute summary
def safe_mean(lst):
    valid = [x for x in lst if x is not None]
    return round(sum(valid) / len(valid), 4) if valid else None

# Weighted composite score: reference-free metrics weighted higher because
# short keyword queries have multiple valid translations, making reference-based
# metrics less reliable. LLM-Judge is the most informative single metric.
WEIGHTS = {
    "LLM-Judge":    0.35,  # primary: handles terminology, brands, cultural adaptation
    "COMET-QE":     0.25,  # primary automatic: reference-free, no reference bias
    "COMET":        0.15,  # secondary: neural, reference-based
    "BERTScore_F1": 0.15,  # secondary: embedding similarity, handles synonyms
    "chrF++":       0.10,  # sanity check: best surface metric for short text
}

def compute_weighted_score(metrics):
    """Compute weighted composite score. All metrics normalized to 0-1 scale."""
    normalized = {
        "LLM-Judge":    metrics["LLM-Judge"] / 100,  # 0-100 → 0-1
        "COMET-QE":     metrics["COMET-QE"],          # already ~0-1
        "COMET":        metrics["COMET"],              # already ~0-1
        "BERTScore_F1": metrics["BERTScore_F1"],       # already ~0-1
        "chrF++":       metrics["chrF++"] / 100,       # 0-100 → 0-1
    }
    return round(sum(WEIGHTS[k] * normalized[k] for k in WEIGHTS), 4)

summary = {
    "opus-mt-fr-en": {
        "chrF++": round(opus_chrf.score, 2),
        "BERTScore_F1": round(sum(opus_bertscore_list) / len(opus_bertscore_list), 4),
        "COMET": round(opus_comet_out.system_score, 4),
        "COMET-QE": round(opus_qe_out.system_score, 4),
        "LLM-Judge": safe_mean(opus_llm_scores),
    },
    "small100": {
        "chrF++": round(sm100_chrf.score, 2),
        "BERTScore_F1": round(sum(sm100_bertscore_list) / len(sm100_bertscore_list), 4),
        "COMET": round(sm100_comet_out.system_score, 4),
        "COMET-QE": round(sm100_qe_out.system_score, 4),
        "LLM-Judge": safe_mean(sm100_llm_scores),
    },
}

for model in summary:
    summary[model]["Weighted_Score"] = compute_weighted_score(summary[model])

with open("metrics_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

# Print summary
print("\n" + "=" * 70)
print("RESULTS SUMMARY")
print("=" * 70)
print(f"\n{'Metric':<20} {'Weight':>8} {'opus-mt-fr-en':>18} {'small100':>18}")
print("-" * 65)
for metric in ["LLM-Judge", "COMET-QE", "COMET", "BERTScore_F1", "chrF++"]:
    w = WEIGHTS[metric]
    v1 = summary["opus-mt-fr-en"][metric]
    v2 = summary["small100"][metric]
    s1 = f"{v1}" if v1 is not None else "N/A"
    s2 = f"{v2}" if v2 is not None else "N/A"
    print(f"{metric:<20} {w:>7.0%} {s1:>18} {s2:>18}")
print("-" * 65)
ws1 = summary["opus-mt-fr-en"]["Weighted_Score"]
ws2 = summary["small100"]["Weighted_Score"]
print(f"{'WEIGHTED SCORE':<20} {'100%':>8} {ws1:>18} {ws2:>18}")

print("\nFiles saved:")
print("  - translation_results.tsv  (per-query translations + all scores)")
print("  - metrics_summary.json     (corpus-level metrics)")
