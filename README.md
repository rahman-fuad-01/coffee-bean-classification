# coffee-bean-classification


## Project Overview
This project develops and evaluates three deep learning image classification models using PyTorch to automatically classify coffee bean types/quality (**Defect**, **Longberry**, **Peaberry**, and **Premium**) from inspection images for automated quality control in coffee processing industries.

## Live Dashboard
* **Streamlit App:** [https://coffee-bean-classification-q2mgdmh353yhvwrxicla93.streamlit.app/](https://coffee-bean-classification-q2mgdmh353yhvwrxicla93.streamlit.app/)

## Dataset
* **Source:** Kaggle — [Coffee Bean Classification Dataset](https://www.kaggle.com/datasets/ardiyanto24/coffee-bean-classification-dataset)
* **Total Labeled Images:** 1,211 images (split into 70% Train: 847, 15% Val: 181, 15% Test: 183)
* **Classes:** `defect`, `longberry`, `peaberry`, `premium`

## Model Comparison (Test Set — 183 Images)
| Model | Test Accuracy | Precision | Recall | F1-Score | Inference Time (ms/img) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Custom CNN | 78.69% | 79.51% | 78.69% | 78.82% | 0.81 ms |
| **MobileNetV2 (Selected)** | **97.81%** | **97.84%** | **97.81%** | **97.81%** | **1.17 ms** |
| ResNet50 | 97.27% | 97.34% | 97.27% | 97.27% | 2.96 ms |

## Repository Structure
* `app.py` — Streamlit web dashboard for real-time inference
* `mobilenet_v2.pt` — Trained MobileNetV2 model weights
* `requirements.txt` — Python dependencies
* `*.ipynb` — Full source code for data preparation, training, validation, and evaluation of all three models

## How to Run Locally
1. Clone this repository:
   ```bash
   git clone [https://github.com/rahman-fuad-01/coffee-bean-classification.git](https://github.com/rahman-fuad-01/coffee-bean-classification.git)
   cd coffee-bean-classification
