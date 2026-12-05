"""Day 14: summarize reviews and answer store questions with Gemini."""

import csv
import json
import os
import urllib.request
from pathlib import Path

from dotenv import load_dotenv

# Read the Gemini key and model name from .env.
ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def ask_gemini(prompt):
    """Send a prompt to Gemini and return its answer."""
    request = urllib.request.Request(
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        data=json.dumps({
            "model": os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            "messages": [{"role": "user", "content": prompt}],
        }).encode("utf-8-sig"),
        headers={
            "Authorization": f"Bearer {os.getenv('GEMINI_API_KEY')}",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(request, timeout=45) as response:
        return json.load(response)["choices"][0]["message"]["content"]


def main():
    # Read the first 80 reviews from Amazon Fine Food Reviews.
    reviews = []
    with (ROOT / "data" / "Amazon_Fine_Food_Review" / "Reviews.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            reviews.append(row["Summary"] + ": " + row["Text"])
            if len(reviews) == 80:
                break

    # Ask Gemini to summarize the reviews and save the answer.
    prompt = "Summarize the main themes in these reviews. Do not invent details.\n\n" + "\n".join(reviews)
    summary = ask_gemini(prompt)
    print("Review summary:\n", summary)
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "day14_review_summaries.json").write_text(
        json.dumps({"all_reviews": summary}, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Use your store information if available, or use this example.
    if (ROOT / "data" / "Store_Policy" / "product_policy.txt").is_file():
        store_info = (ROOT / "data" / "Store_Policy" / "product_policy.txt").read_text(encoding="utf-8")
    else:
        store_info = (
            "Everyday Tote is made of cotton canvas and holds 18 litres. "
            "Unused items can be returned within 30 days with proof of purchase."
        )
        print("\nUsing example store information.")

    for question in ["What products or policies are described?", "What should I contact support about?"]:
        prompt = (
            "You are a helpful store assistant. Answer using only the store information below. "
            "If the answer is missing, say so and suggest contacting support.\n\n"
            f"Store information: {store_info}\n\nQuestion: {question}"
        )
        print("\nQuestion:", question)
        print("Answer:", ask_gemini(prompt))


if __name__ == "__main__":
    main()
