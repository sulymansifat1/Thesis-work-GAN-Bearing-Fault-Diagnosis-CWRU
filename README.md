# Comprehensive Investigation on the Effectiveness of GAN‑Based Data Augmentation for Bearing Fault Diagnosis

![Python](https://img.shields.io/badge/Python-3.9--3.11-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
[![NumPy](https://img.shields.io/badge/NumPy-1.x-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Torchaudio](https://img.shields.io/badge/Torchaudio-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/audio/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-3.x-11557c?logo=plotly&logoColor=white)](https://matplotlib.org/)
[![Seaborn](https://img.shields.io/badge/Seaborn-0.13.x-4C9A2A)](https://seaborn.pydata.org/)
[![Kaggle Notebook](https://img.shields.io/badge/Kaggle-View%20Notebook-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/sulymansifat/effectiveness-of-gan-rolling-bearing-cwru)

This repository contains the code notebook and report for my final-year thesis on GAN‑driven data augmentation for rolling bearing fault diagnosis using the CWRU dataset.

## Table of Contents

- [Project metadata](#project-metadata)
- [Abstract](#abstract)
- [Overview](#overview)
- [Dataset and preprocessing](#dataset-and-preprocessing)
- [Methods](#methods)
- [Key findings](#key-findings)
- [Quickstart](#quickstart)
- [Repository structure](#repository-structure)
- [Results summary (high‑level)](#results-summary-highlevel)
- [Acknowledgements](#acknowledgements)
- [Citation](#citation)
- [License](#license)

## Project metadata

- Author: Md Sulyman Islam Sifat (ID: 211-15-4004)
- University: Daffodil International University (DIU), Dhaka, Bangladesh
- Supervisor: Dr. Md Alamgir Kabir, Assistant Professor & Coordinator, MIS, Dept. of CSE, DIU
- Co‑Supervisor: Mr. Md. Ashaf Uddaula, Lecturer, Dept. of CSE, DIU
- Date: May 14, 2025
- Notebook (Kaggle): https://www.kaggle.com/code/sulymansifat/effectiveness-of-gan-rolling-bearing-cwru

## Abstract

Rolling bearings are critical to the reliable operation of rotating machinery but suffer from scarce run‑to‑failure data and severe class imbalance. This work evaluates GAN‑based data augmentation on the 12 kHz CWRU subset across nine deep architectures (1D/2D CNNs, LSTM, GRU, Transformer, and hybrids). Classical augmentations provide limited gains, whereas GANs—especially DCGAN—yield substantial improvements. We further introduce DCGAN‑CTNet++, an enhanced CNN+Transformer trained on DCGAN‑augmented data, improving accuracy from 46.51% to 83.14%, macro‑precision from 48.43% to 79.73%, macro‑recall from 38.27% to 76.75%, and macro‑F1 from 41.11% to 77.96%.

## Overview

Rolling bearings are pivotal components in rotating machinery, yet real run‑to‑failure data are scarce and heavily imbalanced. This thesis investigates whether Generative Adversarial Networks (GANs) can produce realistic synthetic vibration segments that improve fault diagnosis performance. Using the 12 kHz subset of the Case Western Reserve University (CWRU) bearing dataset, we benchmark nine deep models under three data regimes: raw signals, classical augmentations, and multiple GAN variants. We also introduce DCGAN‑CTNet++, a strengthened CNN+Transformer hybrid trained on DCGAN‑augmented data.

## Dataset and preprocessing

- Dataset: Case Western Reserve University (CWRU) Bearing Data Center, 12 kHz drive‑end subset
- Windowing: 1,024‑sample segments from normalized vibration traces
- Splits: 70% train, 15% validation, 15% test (stratified)
- Classes: Normal, Inner Race fault, Ball fault, Outer Race fault (across several loads)

## Methods

- Classical augmentations: Gaussian noise, random time shift, amplitude scaling
- GAN variants evaluated: DCGAN, WGAN‑GP, cGAN, TimeGAN, VAE‑GAN
- Architectures (9):
	- 1D‑CNN, 2D‑CNN (spectrogram), LSTM, GRU, Transformer
	- Hybrids: CNN+LSTM, CNN+GRU, CNN+Transformer, CRNN+Attention
- Proposed model: DCGAN‑CTNet++
	- Stronger CNN feature extractor + deeper Transformer encoder
	- Dual global pooling and feature fusion
	- Trained on DCGAN‑augmented data

## Key findings

- 1D‑CNN is the most consistently strong baseline across raw and augmented regimes.
- Classical augmentation yields limited gains; GAN‑based augmentation provides larger, statistically meaningful improvements.
- DCGAN produces the most effective synthetic data among the evaluated GANs.
- CNN+Transformer is the weakest baseline; our DCGAN‑CTNet++ significantly improves it:
	- Accuracy: 46.51% ➜ 83.14%
	- Precision (macro): 48.43% ➜ 79.73%
	- Recall (macro): 38.27% ➜ 76.75%
	- F1‑score (macro): 41.11% ➜ 77.96%
- DCGAN augmentation reduces false negatives notably in Ball and Outer Race classes and accelerates convergence during training.

## Quickstart

You can reproduce the experiments by running the notebook locally.

Prerequisites:
- Python 3.9–3.11
- Packages: numpy, torch, torchaudio, scikit‑learn, matplotlib, seaborn

Steps:
1) (Optional) Create and activate a virtual environment, then install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2) Open `effectiveness-of-gan-rolling-bearing-cwru.ipynb` in VS Code or Jupyter.

3) Execute the notebook cells in order. The notebook contains:
	 - Data loading and normalization for the CWRU 12 kHz subset
	 - Classical augmentations and GAN‑based augmentation pipelines
	 - Training scripts for the 9 architectures
	 - Evaluation (accuracy, precision, recall, F1) and confusion matrices

Note: The original CWRU dataset is not stored in this repository. Please download it from the official CWRU Bearing Data Center (https://engineering.case.edu/bearingdatacenter) and adjust any data paths in the notebook if necessary.

## Repository structure

- `effectiveness-of-gan-rolling-bearing-cwru.ipynb` — Main experiment notebook (data prep, augmentation, training, evaluation)
- `Thesis Report.pdf` — Full thesis report (PDF)
- `Thesis Report.txt` — Text export of the thesis report
- `README.md` — This file

## Results summary (high‑level)

- Best baseline: 1D‑CNN on raw and GAN‑augmented data
- Best augmentation: DCGAN among evaluated GANs
- Proposed: DCGAN‑CTNet++ transforms the weakest baseline (CNN+Transformer) into a competitive model with large gains across all metrics

## Acknowledgements

- Case Western Reserve University Bearing Data Center for the dataset
- Daffodil International University (DIU) for supervision and support

If you use this work, please cite the thesis and/or reference this repository. For questions or collaboration, feel free to open an issue.

## Citation

If you found this repository or the Kaggle notebook helpful, please cite:

```bibtex
@misc{Sifat2025_GAN_Bearing_Fault_Diagnosis,
	title        = {Comprehensive Investigation on the Effectiveness of GAN-Based Data Augmentation for Bearing Fault Diagnosis},
	author       = {Md Sulyman Islam Sifat},
	year         = {2025},
	institution  = {Daffodil International University},
	howpublished = {Kaggle Notebook and GitHub repository},
	note         = {Supervisor: Dr. Md Alamgir Kabir; Co-Supervisor: Mr. Md. Ashaf Uddaula},
	url          = {https://www.kaggle.com/code/sulymansifat/effectiveness-of-gan-rolling-bearing-cwru}
}
```

## License

This project is shared for academic and research purposes. If you plan to reuse substantial parts of the code or figures, please open an issue to discuss licensing preferences.
