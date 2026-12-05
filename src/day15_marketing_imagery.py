"""Day 15: create a product marketing image with Stable Diffusion."""

from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline


def main():
    # Change this prompt to describe the image you want.
    prompt = (
        "A cotton canvas tote bag at a sunlit city market, "
        "warm colors, minimal style, professional product photograph, no text"
    )

    # Load the model. The first run downloads it from Hugging Face.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    llm = StableDiffusionPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    ).to(device)

    # Create and save the image.
    image = llm(prompt, generator=torch.Generator(device=device).manual_seed(42)).images[0]
    output = Path(__file__).resolve().parents[1] / "reports" / "day15_marketing" / "tote.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)
    print(f"Image saved: {output}")
    return image


if __name__ == "__main__":
    main()

