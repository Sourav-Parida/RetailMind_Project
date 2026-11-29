"""Day 17: search product images and make a spoken reply with Gemini."""

import base64
import csv
import json
import os
import urllib.request
import wave
from pathlib import Path

from dotenv import load_dotenv

root = Path(__file__).resolve().parents[1]
load_dotenv(root / ".env")


def ask_gemini(model, parts, audio=False):
    request = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        data=json.dumps({
            "contents": [{"parts": parts}],
            "generationConfig": {"responseModalities": ["AUDIO" if audio else "TEXT"]},
        }).encode("utf-8"),
        headers={"x-goog-api-key": os.getenv("GEMINI_API_KEY"), "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)["candidates"][0]["content"]["parts"]


def main():
    catalog = root / "data" / "fashion-product-images-small"
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

    # Collect a small sample of product photos.
    products = []
    with (catalog / "styles.csv").open(encoding="utf-8-sig", newline="") as file:
        for product in csv.DictReader(file):
            if (catalog / "images" / f"{product['id']}.jpg").is_file():
                products.append(product)
            if len(products) == 10:
                break

    # Send the product names and photos to Gemini.
    parts = [{"text": "Find the best matches for a blue casual shirt. Rank up to five products, using their IDs and names."}]
    for product in products:
        image = (catalog / "images" / f"{product['id']}.jpg").read_bytes()
        parts.append({"text": f"Product {product['id']}: {product['productDisplayName']}"})
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(image).decode("ascii")}})
    print("Text search results:\n", ask_gemini(model, parts)[0]["text"])

    # Ask Gemini to find products similar to the first photo.
    parts[0] = {"text": "Compare the first product photo with the others. Rank up to five similar products using their IDs and names."}
    print("\nImage search results:\n", ask_gemini(model, parts)[0]["text"])

    # Generate speech using a Gemini text-to-speech model.
    speech = ask_gemini(
        os.getenv("GEMINI_TTS_MODEL", "gemini-3.5-flash-preview-tts"),
        [{"text": "Say: Your Everyday Tote is made from cotton canvas and holds eighteen liters."}],
        audio=True,
    )
    output = root / "reports" / "day17_voice_reply.wav"
    output.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(24000)
        file.writeframes(base64.b64decode(speech[0]["inlineData"]["data"]))
    print(f"\nSpoken reply saved: {output}")
    return output


if __name__ == "__main__":
    main()
