"""Day 16: make product image variations and a short video."""

from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from diffusers import StableDiffusionImg2ImgPipeline
from PIL import Image


def main():
    root = Path(__file__).resolve().parents[1]
    output = root / "reports" / "day16_variations"
    output.mkdir(parents=True, exist_ok=True)

    # Change this image or prompt to create a different campaign.
    image = Image.open(root / "data" / "fashion-product-images-small" / "images" / "15970.jpg").convert("RGB")
    image = image.resize((512, 512))
    prompt = "Professional product photograph, warm lighting, clean background, retail campaign"

    # Load Stable Diffusion. The first run downloads the model.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = StableDiffusionImg2ImgPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    ).to(device)

    # Create two variations of the product image.
    images = [image]
    for number, strength in enumerate([0.3, 0.5], start=1):
        variation = model(
            prompt=prompt,
            image=image,
            strength=strength,
            generator=torch.Generator(device=device).manual_seed(42),
        ).images[0]
        variation.save(output / f"variation_{number}.png")
        images.append(variation)
        print(f"Saved variation {number}")

    # Fade between the images to make a short video.
    with imageio.get_writer(output / "promo_clip.mp4", fps=12, codec="libx264") as video:
        for first, second in zip(images, images[1:]):
            for frame in range(13):
                video.append_data(np.asarray(Image.blend(first, second, frame / 12)))
            for _ in range(6):
                video.append_data(np.asarray(second))
    print(f"Images and video saved in: {output}")
    return output / "promo_clip.mp4"


if __name__ == "__main__":
    main()
