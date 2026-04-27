"""
LLM-as-Judge for MT evaluation using Amazon Bedrock (Claude).

Prerequisites:
  pip install boto3 pandas

Authentication:
  Configure AWS credentials via any standard method:
    - aws configure
    - Environment variables (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_SESSION_TOKEN)
    - IAM role (if running on EC2/Lambda)
  The caller must have bedrock:InvokeModel permission.

Usage:
  python llm_judge_bedrock.py
  Reads translation_results.tsv, scores both models, writes llm_judge_results.json
"""

import boto3
import json
import pandas as pd
import time

MODEL_ID = "anthropic.claude-opus-4-20250514"
REGION = "us-east-1"
BATCH_SIZE = 70  # 70 queries per API call (140 total = 2 calls per model)

SYSTEM_PROMPT = """You are evaluating French-to-English translations of e-commerce search queries from Canadian French customers.

For each translation, rate quality from 0-100:
- 100: Perfect translation that would find the right products in an English e-commerce search
- 75-99: Good translation, minor issues but would still find relevant products
- 50-74: Understandable but would likely return wrong/fewer products
- 25-49: Poor translation, significant meaning loss
- 0-24: Wrong, untranslated, or nonsensical

Key considerations:
- Brand names (bonne maman, caprice des dieux, axe, brut, nerf, maille, liberté, etc.) should be PRESERVED as-is, not translated literally
- Cultural adaptation matters: "vendredi fou" = "black friday", "action de grâce" = "thanksgiving", "cyberlundi" = "cyber monday"
- Multiple valid translations exist: "croustilles" can be "chips" or "crisps"
- These are search queries, not sentences — product terminology accuracy is what matters

Respond with ONLY a JSON array of objects, one per translation, in order:
[{"id": <number>, "score": <0-100>, "explanation": "<brief reason>"}]"""


def build_user_prompt(pairs, start_id):
    lines = [
        f'{start_id + i}. FR: "{src}" → EN: "{mt}"'
        for i, (src, mt) in enumerate(pairs)
    ]
    return "Translations to evaluate:\n" + "\n".join(lines)


def call_bedrock(client, prompt):
    response = client.invoke_model(
        modelId=MODEL_ID,
        contentType="application/json",
        accept="application/json",
        body=json.dumps({
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 8192,
            "system": SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": prompt}],
        }),
    )
    result = json.loads(response["body"].read())
    text = result["content"][0]["text"]
    # Extract JSON array from response
    start = text.index("[")
    end = text.rindex("]") + 1
    return json.loads(text[start:end])


def score_model(client, model_name, sources, translations):
    all_scores = []
    for batch_idx, i in enumerate(range(0, len(sources), BATCH_SIZE)):
        batch = list(zip(sources[i:i + BATCH_SIZE], translations[i:i + BATCH_SIZE]))
        prompt = build_user_prompt(batch, start_id=i + 1)
        print(f"  Scoring queries {i + 1}-{min(i + BATCH_SIZE, len(sources))}...")
        results = call_bedrock(client, prompt)
        all_scores.extend(results)

        # Save each batch to match expected file format
        outfile = f"llm_judge_{model_name}_batch{batch_idx}_result.json"
        with open(outfile, "w") as f:
            json.dump(results, f, indent=2)
        print(f"  Saved {outfile}")

        if i + BATCH_SIZE < len(sources):
            time.sleep(1)  # rate limit courtesy
    return all_scores


def main():
    df = pd.read_csv("translation_results.tsv", sep="\t")
    sources = df["french_query"].tolist()

    client = boto3.client("bedrock-runtime", region_name=REGION)

    print("Scoring opus-mt-fr-en...")
    opus_results = score_model(client, "opus", sources, df["opus_mt_fr_en"].tolist())

    print("Scoring small100...")
    sm100_results = score_model(client, "sm100", sources, df["small100"].tolist())

    # Save raw results
    output = {"opus-mt-fr-en": opus_results, "small100": sm100_results}
    with open("llm_judge_results.json", "w") as f:
        json.dump(output, f, indent=2)

    # Update the TSV
    df["opus_llm_score"] = [r["score"] for r in opus_results]
    df["opus_llm_explanation"] = [r["explanation"] for r in opus_results]
    df["sm100_llm_score"] = [r["score"] for r in sm100_results]
    df["sm100_llm_explanation"] = [r["explanation"] for r in sm100_results]
    df.to_csv("translation_results.tsv", sep="\t", index=False)

    # Print summary
    opus_mean = sum(r["score"] for r in opus_results) / len(opus_results)
    sm100_mean = sum(r["score"] for r in sm100_results) / len(sm100_results)
    print(f"\nLLM-Judge Mean Scores:")
    print(f"  opus-mt-fr-en: {opus_mean:.1f}/100")
    print(f"  small100:      {sm100_mean:.1f}/100")
    print(f"\nSaved to llm_judge_results.json and updated translation_results.tsv")


if __name__ == "__main__":
    main()
