# ShapeQuery

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/iriya101/shape-query/blob/main/shape_query.ipynb)

ShapeQuery is a small PyTorch visual question answering experiment. It takes a synthetic image with two colored objects and predicts the color of the object named in a short question. A shared CNN encodes the two image slots, and the question embedding attends to one of them. Training uses answer labels only, without labels for the attention target.

<img src="example.png" alt="A yellow square and a red circle on a dark background" width="288">

On the same image, “Which color does the circle have?” returns **red** and “What color is the square?” returns **yellow**.

## Results

| Model | Parameters | Question accuracy | Both questions correct |
|---|---:|---:|---:|
| Image + question | 24,534 | **94.69%** | **89.75%** |
| Image only | 19,254 | 50.00% | 0.00% |
| Question only | 870 | 16.00% | 3.12% |

Results are from a local CPU run with PyTorch 2.8.0 and seed 42. The test set contains 800 scenes and 1,600 questions. “Both questions correct” requires the model to answer both questions about the same image correctly. Each scene has two different colors, so a deterministic image-only model can get at most one of its two questions right. The expected per-question accuracy of a uniform random guess is 16.67%.

The generator uses separate random seeds for the 2,400 training, 400 validation, and 800 test scenes. Both questions for a scene stay in the same split. The training script selects each model's checkpoint by validation accuracy and evaluates it on the test split afterward. [Metrics and epoch history](metrics.json) · [Trained weights](shape-query.pt)

## Run locally

With Python 3.10 or later:

```sh
python -m pip install -r requirements.txt
python train.py --device cpu
python predict.py example.png "Which color does the circle have?"
python predict.py example.png "What color is the square?" --checkpoint outputs/shape-query.pt
```

The first prediction uses the published checkpoint. The second uses the checkpoint from your run. Training writes `outputs/shape-query.pt` and `outputs/metrics.json`. Use `--device auto` to select CUDA when available. The Colab notebook runs the same training script and shows the paired inference example.

## Dataset and limits

The generator draws a circle, square, triangle, or diamond in each of two fixed slots, with random colors, sizes, positions within each slot, and background tint. Each image gets one question per object. No external images or downloads are required to generate the dataset.

The benchmark measures whether the model uses the image and the question together under a controlled setup. It uses a small vocabulary, two question templates and a fixed image layout. The results apply to synthetic scenes from this generator, with no evaluation on real photographs or free-form questions.
