<div align="center">

# Volumetric Multimodality Neural Network

**3D V-Net Adaptation for Multi-Modality MRI Brain Tumor Segmentation**

[![Paper PDF](https://img.shields.io/badge/Paper-SIPAIM%20%2F%20SPIE%202017-5b8dee?style=flat-square)](https://cinfonia.uniandes.edu.co/wp-content/uploads/2021/06/cdr_sipaim2017.pdf)
[![MICCAI BraTS](https://img.shields.io/badge/Benchmark-MICCAI%202017%20BraTS-a78bfa?style=flat-square)](https://biomedicalcomputervision.uniandes.edu.co/)
[![License: MIT](https://img.shields.io/badge/License-MIT-34d399?style=flat-square)](#license)

*Laura Silvana Castillo, Laura Daza, Luis Carlos Rivera Monroy, Pablo Arbeláez*
*Biomedical Computer Vision Group (BCV), Universidad de los Andes*

</div>

---

## Overview

Adaptation of the 3D **V-Net** volumetric convolutional neural network architecture for brain lesion and tumor segmentation from **4-channel multi-modality MRI** volumes (e.g., FLAIR, DWI, T1, T1c), developed for the **MICCAI 2017 BraTS Challenge** and published at **SIPAIM / SPIE 2017**.

- **Paper:** *Volumetric Multimodality Neural Network for Brain Tumor Segmentation* ([PDF](https://cinfonia.uniandes.edu.co/wp-content/uploads/2021/06/cdr_sipaim2017.pdf))
- **Follow-up (MICCAI Brainlesion Workshop 2017):** *Brain Tumor Segmentation and Parsing on MRIs Using Multiresolution Neural Networks* ([PDF](https://biomedicalcomputervision.uniandes.edu.co/wp-content/uploads/2021/06/cdra_miccai2017.pdf))

---

## Getting Started

These instructions will get you a copy of the project up and running on your local machine for training and testing.

### Prerequisites

- **Python 2** (legacy Caffe-3D environment)
- **SimpleITK** — [Installation Guide](https://simpleitk.org/)
- **3D-Caffe** — [faustomilletari/3D-Caffe](https://github.com/faustomilletari/3D-Caffe)
- **CUDA with cuDNN**

### Expected Dataset Structure

Medical image volumes should be in standard volumetric formats (`.nii`, `.nii.gz`, `.mhd`, etc.) organized as follows:

```text
Volumetric-Multimodality-Neural-Network/
├── README.md
├── main.py
├── DataManager.py
├── utilities.py
├── pyLayer.py
├── VNet2.py
├── Prototxt/
│   ├── test_noPooling_ResNet_cinque2.prototxt
│   └── train_noPooling_ResNet_cinque2.prototxt
├── Train/
│   ├── 1_channel1.nii
│   ├── 1_channel2.nii
│   ├── 1_channel3.nii
│   ├── 1_channel4.nii
│   └── 1_segmentation.nii
└── Test/
    ├── 1_channel1.nii
    ├── 1_channel2.nii
    ├── 1_channel3.nii
    └── 1_channel4.nii
```

Here `channel1`–`channel4` correspond to the four co-registered MRI modalities (e.g., FLAIR, DWI, T1, T1c).

### Training

Configure the file paths and training hyperparameters in `main.py`, then run:

```bash
python main.py -train
```

Trained model snapshots are saved under `Models/MRI_cinque_snapshots/`.

> **Note:** Volumetric 3D training has high memory requirements; an NVIDIA GPU with CUDA and cuDNN is strongly recommended.

### Testing / Inference

Update `main.py` to select the checkpoint iteration you want to evaluate, then run:

```bash
python main.py -test
```

Predicted segmentations are written to `Results/`.

---

## Qualitative Results

Sample segmentation outputs from the best trained model:

![Segmentation results](Results.png)

---

## Citation

If you use this codebase or reference our results, please cite:

```bibtex
@inproceedings{castillo2017volumetric,
  title     = {Volumetric multimodality neural network for brain tumor segmentation},
  author    = {Castillo, Laura Silvana and Daza, Laura and Rivera, Luis Carlos and Arbel{\'a}ez, Pablo},
  booktitle = {13th International Symposium on Medical Information Processing and Analysis (SIPAIM / SPIE)},
  year      = {2017},
  url       = {https://cinfonia.uniandes.edu.co/wp-content/uploads/2021/06/cdr_sipaim2017.pdf}
}
```

---

## References & Acknowledgments

- Based on the [V-Net paper](https://arxiv.org/abs/1606.04797) (Milletari et al., 2016) and the [3D-Caffe implementation](https://github.com/faustomilletari/3D-Caffe) by `@faustomilletari`.

## Authors

- Silvana Castillo ([@SilvanaC](https://github.com/SilvanaC))
- Laura Daza ([@lauradaza](https://github.com/lauradaza))
- Luis Carlos Rivera Monroy ([@luiscarm9](https://github.com/luiscarm9))

## License

This project is licensed under the MIT License.
