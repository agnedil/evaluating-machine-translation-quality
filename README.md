# MT Benchmark: French-to-English E-Commerce Query Translation

Compares **Helsinki-NLP/opus-mt-fr-en** and **alirezamsh/small100** on 140 Canadian French e-commerce search queries using LLM-as-Judge, COMET-QE, COMET, BERTScore, and chrF++.

## Setup

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### HuggingFace Token (required)

The COMET-QE model (`Unbabel/wmt22-cometkiwi-da`) is gated. You need to:

1. Create an account at https://huggingface.co
2. Accept the model license at https://huggingface.co/Unbabel/wmt22-cometkiwi-da
3. Log in locally:
```bash
huggingface-cli login --token YOUR_HF_TOKEN
```

### AWS Credentials (optional, for LLM-as-Judge only)

Only needed if you want to re-run the LLM-as-Judge evaluation. Requires access to Amazon Bedrock with Claude Opus 4.

```bash
aws configure
```

## Running

### Step 1: Main benchmark

```bash
python mt_benchmark.py
```

This will:
- Download both translation models (~600MB each, first run only)
- Download COMET and COMET-QE evaluation models (~1.5GB each, first run only)
- Translate all 140 queries with both models
- Compute chrF++, BERTScore, COMET, and COMET-QE scores
- Load pre-computed LLM-as-Judge scores from the included JSON files
- Output `translation_results.tsv` and `metrics_summary.json`

Runtime: ~5 minutes on CPU.

### Step 2 (optional): Re-run LLM-as-Judge via Bedrock

```bash
python llm_judge_bedrock.py
```

This will:
- Read translations from `translation_results.tsv`
- Call Claude Opus 4 via Amazon Bedrock to score each translation (4 API calls total)
- Save per-batch results to `llm_judge_{opus,sm100}_batch{0,1}_result.json`
- Update `translation_results.tsv` with fresh LLM scores

Pre-computed LLM judge results are already included, so this step is only needed to reproduce or update those scores.

## Output Files

| File | Description |
|---|---|
| `translation_results.tsv` | Per-query translations + all metric scores + LLM explanations |
| `metrics_summary.json` | Corpus-level metrics for both models |
| `reference_translations.tsv` | 140 English reference translations |
| `llm_judge_*_result.json` | Raw LLM-as-Judge scores and explanations (4 files) |
| `summary_report.md` | Full written analysis and recommendation |
