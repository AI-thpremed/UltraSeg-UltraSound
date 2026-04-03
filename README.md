# UltraSeg-UltraSound

Ultra-lightweight CNN for real-time Point-of-Care Ultrasound (POCUS) segmentation. Adapted from colonoscopic polyp segmentation to support heterogeneous ultrasound domains including dual-class ROI scenarios (e.g., fetal head and pubic symphysis).

## Overview

This repository implements the systematic adaptation of **UltraSeg**—originally developed for real-time colonoscopic polyp segmentation—to ultrasound imaging. The architecture maintains sub-million parameter scales (130K/500K variants) while achieving clinical-grade accuracy comparable to 31M-parameter UNet and 105M-parameter TransUNet.

**Key Adaptations:**
- **Receptive Field Extension**: Enhanced Dilated Block (EDB) with dilation rates [2,4,6] optimized for deep-seated ultrasound structures
- **Dual-Class Support**: Extended architecture for simultaneous multi-class ROI segmentation (e.g., PSFHS dataset: fetal head + pubic symphysis)
- **Boundary-Aware Supervision**: Joint region-boundary deep supervision addressing low-contrast ultrasound boundaries

## Quick Start

### Step 1: Prepare Boundary Ground Truth
Generate boundary annotations for deep supervision:
python makedata/new_boundary.py

### Step 2: Train
For one ROI Segmentation run: 
train_ultraseg.py

For dual ROI segmentation run:
train_ultraseg_multi.py    


