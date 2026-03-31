# Aegis-MedMNIST: Hierarchical Manifold-Based OOD Detection
**Author:** DIVYANSH MALAV  
**Registration No:** 23BAI10818  
**Institution:** VIT Bhopal University  

## Project Summary
Clinical AI models are highly performant but often fail to recognize "Out-of-Distribution" (OOD) samples, leading to unsafe predictions. **Aegis-MedMNIST** is a modern safety layer designed to flag these anomalies before processing. It leverages a hierarchical **Swin Transformer V2 (Tiny)** backbone as a feature extractor and a reconstruction bottleneck to measure manifold fidelity.

## Technical Architecture
Unlike previous ViT-based models, Aegis-MedMNIST utilizes the **Swin Transformer V2-Tiny (swin_v2_t)**. This architecture uses shifted windows to capture long-range spatial dependencies in medical images more efficiently across multiple scales.

### Mathematical Logic
The system maps a clinical image $x$ to a 768-dimensional latent vector $z = E(x)$. The "Aegis" manifold decoder $D$ then attempts to reconstruct this vector on the learned distribution (ChestMNIST). The Anomaly Score is defined as the Mean Squared Error (MSE):

$$\text{Score}(x) = \frac{1}{768} \sum_{i=1}^{768} (z_i - \hat{z}_i)^2$$

Where $\hat{z} = D(E(x))$. If the score exceeds a threshold (e.g., 0.05), the sample is flagged as an anomaly.

## Implementation Details
- **Encoder:** `swin_v2_t` (Pre-trained on ImageNet-1K, Frozen)
- **Decoder:** 2-layer Linear Bottleneck (1024 hidden units, 0.3 Dropout)
- **Training Domain:** ChestMNIST (Target), 10 Epochs, Adam Optimizer (LR: 1e-4)

## Validation Results (Captured March 31, 2026)
| Dataset Category | Mean MSE Score | Aegis Verdict |
| :--- | :--- | :--- |
| **Chest X-Ray (Target)** | **0.007831** | **ACCEPTED** |
| Blood Cell (OOD) | 0.281774 | **REJECTED** |
| Gaussian Noise | 0.189520 | **REJECTED** |

## Setup and Usage
1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run Diagnostic Script:**
   To test an image file for clinical distribution validity:
   ```bash
   python main.py --image test_samples/chest_sample.png
   ```

---
*Aegis-MedMNIST serves as a cryptographic-like reliability layer for medical imaging distributions.*