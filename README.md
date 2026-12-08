# Vision AI App

A small CNN that classifies clothing images, says "not a supported item" for images that are not clothing, says "not sure" when its confidence is low, and is packaged as an upload API (FastAPI) and a web demo file (Gradio). It was trained and tested on the real Fashion-MNIST data.

![Sample predictions](sample_predictions.png)

## Problem

A trained image model in a notebook helps nobody. A real vision app also has to say "I do not know" for images it was never trained on, accept uploaded files safely, and be packaged so someone else can run it.

## What it builds

1. **A CNN** (2 convolution layers, 417 KB) trained on Fashion-MNIST: 60,000 training images, 10 clothing classes.
2. **An 11th class, "Other (not a clothing item)",** trained on 6,000 generated non-clothing images (random noise, blocky noise, random lines and rectangles, handwritten digits), so the model can say "none of these".
3. **A confidence fallback:** a clothing prediction under 60% confidence becomes "not sure".
4. **A FastAPI service** with `/health`, `/predict` (image upload) and `/metrics`. It rejects files that are not images (400) and files over 2 MB (413).
5. **A Gradio `app.py`** for a free Hugging Face Space, and a **Dockerfile**.

## Results (from the executed run)

| Metric | Value |
|---|---|
| Overall test accuracy (10 clothing classes + Other, 10,800 images) | 89.8% |
| Accuracy on the 10 real clothing classes (10,000 test images) | 89.0% |
| "Other" images flagged (images like the training ones, 800) | 100% |
| Training | 66,000 images, 4 epochs, 144 s on a CPU |
| Model size / one prediction | 417 KB / 0.64 ms |

**Weakest class:** Shirt, with recall 59.7% and F1 0.686. The most common mistakes are Shirt called T-shirt/top (146 times), Shirt called Coat (105) and Shirt called Pullover (90).

![Confusion matrix](confusion_matrix.png)

### The fallback test on images the model never saw

The 4 kinds below were not used to make the "Other" class (100 images each):

| Unseen image type | Flagged (Other or not sure) | Wrongly called a clothing item |
|---|---|---|
| Text | 100 | 0 |
| Checkerboard | 100 | 0 |
| Rings | 100 | 0 |
| Stripes | 61 | 39 |
| **Overall** | **90.2%** | **9.8%** |

Stripes are the gap: 39 of 100 stripe images were still called a clothing item.

### Confidence

| Metric | Value |
|---|---|
| Average confidence when the prediction is right | 0.924 |
| Average confidence when the prediction is wrong | 0.661 |
| Real test images that fall under the 60% rule ("not sure") | 9.05% |

### API test (real uploads to the running service)

- 6 of the first 6 real test images were classified correctly through the API.
- 3 images that are not clothing (random noise, text, a 200x200 noise image) were all answered "not a supported item".
- A text file returned 400, a 3 MB file returned 413, and a request with no file returned 422.
- The server logged an average of 1.69 ms per prediction on 9 requests (model time inside the server, not including the upload).

## Project update checklist

- **Evaluation and accuracy:** per-class precision, recall and F1, a confusion matrix, and a separate test on 4 kinds of images that were never used in training.
- **Source citations for RAG responses:** not applicable, this project has no LLM or RAG part.
- **Cost and latency tracking:** no paid API is used, so the cost is zero. Training took 144 s on a CPU, the model is 417 KB, one in-process prediction takes 0.64 ms, and the API reports its own latency on every response and in `/metrics`.
- **Fallbacks when it does not know the answer:** an "Other" class for non-clothing images, a "not sure" answer under 60% confidence, and safe rejection of bad or oversized uploads.

## STAR summary

- **Situation:** A clothing classifier always picks one of its classes, even for images that are not clothing, and a notebook model cannot be used by anyone else.
- **Task:** Build an image classifier that can say "not a supported item" or "not sure", and serve it behind an upload API.
- **Action:** Trained a small PyTorch CNN on Fashion-MNIST with an extra "Other" class made from noise, shapes and digits, added a 60% confidence rule, and wrapped it in a FastAPI service plus a Gradio demo file.
- **Result:** 89.0% accuracy on the 10 clothing classes, 90.2% of 400 never-seen non-clothing images flagged (text, checkerboards and rings 100%, stripes 61%), and an upload API that classified 6 of 6 test images correctly and rejected a text file and an oversized file.

## How to run

1. Open `vision_ai_app.ipynb` in Google Colab.
2. Click Runtime > Run all (a GPU makes training faster, but a CPU works).
3. No API key is needed, the data downloads automatically.

The notebook creates a folder `vision_app` with `model_def.py`, `main.py`, `app.py`, `model.pt`, `classes.json`, `requirements.txt` and a `Dockerfile`.

## Files

| File | What it is |
|---|---|
| `vision_ai_app.ipynb` | The Colab notebook with the full run |
| `sample_images.png`, `sample_predictions.png`, `confusion_matrix.png` | Charts from the run |
| `requirements.txt` | Python packages |

## Limitations

- **It works on Fashion-MNIST style images only:** 28x28 grayscale, a light item on a dark background. It was not tested with real colour photos, and real photos would likely be classified poorly. The "200x200 photo-style" test image in the run was random noise, not a real photo.
- **The "Other" class was tested on easy cases.** The 100% recall is on images made the same way as the training ones, and the unseen types (text, checkerboards, rings, stripes) are all simple patterns. Stripes got through 39% of the time, so harder non-clothing images, such as a real photo of a banana, may be called clothing.
- **Shirt is weak:** 59.7% recall, mostly confused with T-shirt/top, Coat and Pullover.
- **The web demo was not launched.** The notebook checks that the Gradio interface builds and its function runs, but it was not hosted on a Hugging Face Space.
- **The Dockerfile was not built.** Colab has no Docker engine.
- **Only a small CNN trained for 4 epochs,** with no tuning; accuracy around 89-90% is typical for this kind of model on this dataset.

## Skills

Python, PyTorch, CNN image classification, FastAPI, Gradio, out-of-distribution fallback, model serving, Docker, scikit-learn, matplotlib
