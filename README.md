# IGUS-Seg

**IGUS-Seg: An Ingredient-Guided Knowledge Transfer with Uncertainty-aware Supervision for Open-Vocabulary Food Segmentation**

Official implementation of our paper accepted by *IEEE Transactions on Image Processing (TIP)*.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.8-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-1.13.1-red.svg)

## 📝 Overview

**IGUS-Seg** is a framework for open-vocabulary food semantic segmentation that integrates training-only ingredient guidance with uncertainty-aware boundary learning. During training, prediction-level self-distillation transfers ingredient-level semantic priors into visual representations. Boundary-supervised geometric rectification further improves boundary localization by adaptively modulating geometric residuals according to spatial uncertainty. At inference, IGUS-Seg requires only the input image and candidate category names.

1. **Progressive Cross-Modal Fusion (PCMF)** integrates ingredient semantics with visual features to alleviate semantic confusion.
2. **Prediction-level Self-Distillation** transfers ingredient-level semantic priors to the visual representation space without requiring ingredient descriptions at inference.
3. **Uncertainty-aware Boundary Learning with Privileged Supervision (UaBL-PS)** adaptively modulates geometric residuals to refine segmentation features and improve boundary localization.

## 🏗️ Framework

<img width="9500" height="5870" alt="frame" src="https://github.com/user-attachments/assets/ee1d55d7-d0db-4aa3-ab17-a85ac8884bcd" />

