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

## 🚀 Getting Started

### Environment Setup

IGUS-Seg is implemented in PyTorch and built upon Detectron2.

Our development environment is as follows:

- Python 3.8
- PyTorch 1.13.1
- CUDA 11.7

Create a virtual environment:

```bash
conda create -n igusseg python=3.8 -y
conda activate igusseg
```

Install PyTorch:

```bash
pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
```

Install additional dependencies:

```bash
pip install -r requirements.txt
```

## 🙏 Acknowledgements

Our implementation is based on
[CAT-Seg](https://github.com/KU-CVLAB/CAT-Seg),
[Detectron2](https://github.com/facebookresearch/detectron2),
and [CLIP](https://github.com/openai/CLIP).
We sincerely thank the authors for their excellent work
and publicly available code.

## 📖 Citation

If you find our work helpful for your research, please consider citing our paper:

```bibtex
@article{wang2026igusseg,
  title={{IGUS-Seg}: An Ingredient-Guided Knowledge Transfer with Uncertainty-aware Supervision for Open-Vocabulary Food Segmentation},
  author={Wang, Sen and Xiong, Hao and Min, Weiqing and Hou, Sujuan and Zhou, Huiyu and Wang, Jing and Jiang, Shuqiang},
  journal={IEEE Transactions on Image Processing},
  year={2026},
  note={Early Access},
  publisher={IEEE},
  doi={10.1109/TIP.2026.3765797}
}
```

