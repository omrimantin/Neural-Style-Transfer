---
title: Neural Style Transfer
emoji: 🎨
colorFrom: purple
colorTo: cyan
sdk: docker
pinned: false
---

# Neural Style Transfer

A web app that applies artistic styles to photos using deep learning (VGG19 + PyTorch).

Upload a content photo, pick a style (or upload your own), and the neural network blends them together.

## How it works

Uses the VGG19 feature extractor to separate content and style from images. Gradient descent then optimizes a generated image to match the content features of your photo and the style features (gram matrices) of the chosen artwork.

## Setup

```bash
pip install -r requirements.txt
python app.py
```

Then open `http://localhost:5000` in your browser.

## Project structure

```
app.py          # Flask web server
utils.py        # Image loading, VGG19 model, feature extraction
losses.py       # Content and style loss functions
train.py        # Standalone training script (no web UI)
templates/      # Frontend (index.html)
images/style/   # Built-in style presets
images/content/ # Example content images
```

## Notes

- Runs on GPU automatically if CUDA is available, otherwise CPU
- Larger iteration counts = higher quality but slower
- Style strength controls how much the artistic style dominates
