"""Run inference on a 48 × 24 RGB scene with a saved multimodal checkpoint."""

import argparse
from pathlib import Path

import torch
from PIL import Image

from data import COLOR_NAMES, IMAGE_SIZE, VOCAB, image_tensor, tokenize
from model import ShapeQuery


def load_model(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (checkpoint["colors"] != COLOR_NAMES or checkpoint["vocab"] != VOCAB
            or checkpoint["image_size"] != IMAGE_SIZE):
        raise ValueError("Checkpoint metadata does not match this version of ShapeQuery")
    model = ShapeQuery()
    model.load_state_dict(checkpoint["weights"])
    return model.eval()


@torch.inference_mode()
def predict(model, image, question):
    if image.size != IMAGE_SIZE:
        raise ValueError(f"Expected an image of size {IMAGE_SIZE}, got {image.size}")
    pixels = image_tensor(image).unsqueeze(0)
    words = tokenize(question).unsqueeze(0)
    probabilities = model(pixels, words).softmax(1).squeeze(0)
    index = int(probabilities.argmax())
    return COLOR_NAMES[index], float(probabilities[index])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("question")
    parser.add_argument("--checkpoint", type=Path, default=Path("shape-query.pt"))
    args = parser.parse_args()
    model = load_model(args.checkpoint)
    with Image.open(args.image) as image:
        answer, confidence = predict(model, image, args.question)
    print(f"{answer} ({confidence:.1%})")


if __name__ == "__main__":
    main()
