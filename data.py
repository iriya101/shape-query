"""Deterministic two-object scenes and paired color questions."""

import re
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset

SHAPES = ("circle", "square", "triangle", "diamond")
COLORS = {
    "red": (232, 59, 71),
    "green": (58, 190, 83),
    "blue": (61, 114, 235),
    "yellow": (237, 204, 58),
    "purple": (177, 83, 219),
    "orange": (250, 144, 56),
}
COLOR_NAMES = tuple(COLORS)
TEMPLATES = ("What color is the {shape}?", "Which color does the {shape} have?")
SLOT_SIZE = 24
IMAGE_SIZE = (2 * SLOT_SIZE, SLOT_SIZE)
MAX_TOKENS = 6

# Padding occupies index 0. Token IDs are stable across runs.
TEMPLATE_WORDS = set(re.findall(r"[a-z]+", " ".join(TEMPLATES).lower())) - {"shape"}
VOCAB = {word: index for index, word in enumerate(sorted(TEMPLATE_WORDS | set(SHAPES)), 1)}


def tokenize(question):
    words = re.findall(r"[a-z]+", question.lower())
    if len(words) > MAX_TOKENS or any(word not in VOCAB for word in words):
        raise ValueError(f"Use a supported template: {TEMPLATES}")
    shape_words = [word for word in words if word in SHAPES]
    if len(shape_words) != 1:
        raise ValueError("The question must name one of: " + ", ".join(SHAPES))
    tokens = [VOCAB[word] for word in words]
    return torch.tensor(tokens + [0] * (MAX_TOKENS - len(tokens)), dtype=torch.long)


def image_tensor(image):
    return torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1)


def draw_shape(draw, shape, rgb, center, radius):
    x, y = center
    box = (x - radius, y - radius, x + radius, y + radius)
    if shape == "circle":
        draw.ellipse(box, fill=rgb)
    elif shape == "square":
        draw.rectangle(box, fill=rgb)
    elif shape == "triangle":
        draw.polygon([(x, y - radius), (x - radius, y + radius),
                      (x + radius, y + radius)], fill=rgb)
    else:
        draw.polygon([(x, y - radius), (x + radius, y),
                      (x, y + radius), (x - radius, y)], fill=rgb)


@dataclass(frozen=True)
class Scene:
    image: Image.Image
    questions: tuple[str, str]
    labels: tuple[int, int]


def make_scene(rng):
    shapes = rng.choice(SHAPES, size=2, replace=False)
    labels = tuple(int(index) for index in rng.choice(len(COLORS), size=2, replace=False))
    background = tuple(rng.integers(12, 37, size=3).tolist())
    image = Image.new("RGB", IMAGE_SIZE, color=background)
    draw = ImageDraw.Draw(image)
    for slot, (shape, label) in enumerate(zip(shapes, labels)):
        dx, dy = rng.integers(-2, 3, size=2).tolist()
        center = (slot * SLOT_SIZE + SLOT_SIZE // 2 + dx, SLOT_SIZE // 2 + dy)
        base = COLORS[COLOR_NAMES[label]]
        rgb = tuple(np.clip(base + rng.integers(-14, 15, size=3), 0, 255).tolist())
        draw_shape(draw, shape, rgb, center, int(rng.integers(6, 10)))
    questions = tuple(rng.choice(TEMPLATES).format(shape=shape) for shape in shapes)
    return Scene(image, questions, labels)


class ShapeQuestions(Dataset):
    """Both questions for a scene share an image and have different answers."""

    def __init__(self, scenes, seed):
        rng = np.random.default_rng(seed)
        images, questions, labels = [], [], []
        for _ in range(scenes):
            scene = make_scene(rng)
            images.append(image_tensor(scene.image))
            questions.extend(tokenize(question) for question in scene.questions)
            labels.extend(scene.labels)
        self.images = torch.stack(images)
        self.questions = torch.stack(questions)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.images[index // 2], self.questions[index], self.labels[index]
