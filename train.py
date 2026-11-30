"""Train three models and export test metrics and the best multimodal weights."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from data import COLOR_NAMES, IMAGE_SIZE, VOCAB, ShapeQuestions
from model import MODES, ShapeQuery


@torch.inference_mode()
def evaluate(model, batches, device):
    model.eval()
    correct_batches = []
    for images, questions, labels in batches:
        predictions = model(images.to(device), questions.to(device)).argmax(1)
        correct_batches.append(predictions.cpu().eq(labels))
    correct = torch.cat(correct_batches)
    return {
        "question_accuracy": correct.float().mean().item(),
        "both_questions_correct": correct.reshape(-1, 2).all(1).float().mean().item(),
    }


def fit(mode, splits, args, device):
    torch.manual_seed(args.seed)
    train, validation, test = splits
    train_loader = DataLoader(
        train, batch_size=args.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    validation_loader = DataLoader(validation, batch_size=args.batch_size)
    test_loader = DataLoader(test, batch_size=args.batch_size)
    model = ShapeQuery(mode).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    best_accuracy = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = torch.zeros((), device=device)
        for images, questions, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(images.to(device), questions.to(device))
            loss = loss_fn(logits, labels.to(device))
            loss.backward()
            optimizer.step()
            total_loss += loss.detach() * len(labels)

        validation_scores = evaluate(model, validation_loader, device)
        accuracy = validation_scores["question_accuracy"]
        history.append({
            "epoch": epoch,
            "train_loss": total_loss.item() / len(train),
            "validation": validation_scores,
        })
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_epoch = epoch
            best_weights = {
                name: weight.detach().cpu().clone()
                for name, weight in model.state_dict().items()
            }
        print(f"{mode:>14}  epoch {epoch:02d}  validation {accuracy:.2%}", flush=True)

    model.load_state_dict(best_weights)
    report = {
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "best_epoch": best_epoch,
        "test": evaluate(model, test_loader, device),
        "history": history,
    }
    return report, best_weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--train-scenes", type=int, default=2400)
    parser.add_argument("--val-scenes", type=int, default=400)
    parser.add_argument("--test-scenes", type=int, default=800)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads, args.train_scenes,
           args.val_scenes, args.test_scenes) < 1:
        parser.error("epochs, batch size, threads and scene counts must be positive")
    if args.seed < 0 or args.learning_rate <= 0:
        parser.error("provide a nonnegative seed and a positive learning rate")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this runtime")
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=True)

    counts = (args.train_scenes, args.val_scenes, args.test_scenes)
    splits = tuple(ShapeQuestions(count, args.seed + offset)
                   for offset, count in enumerate(counts))
    metrics = {
        "device": device,
        "pytorch": str(torch.__version__),
        "seed": args.seed,
        "scenes": dict(zip(("train", "validation", "test"), counts)),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "models": {},
    }
    for mode in MODES:
        report, weights = fit(mode, splits, args, device)
        metrics["models"][mode] = report
        if mode == "image+question":
            torch.save({
                "weights": weights, "colors": COLOR_NAMES,
                "vocab": VOCAB, "image_size": IMAGE_SIZE,
            }, args.output / "shape-query.pt")
        print(f"{mode:>14}  test {report['test']['question_accuracy']:.2%}", flush=True)
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    main()
