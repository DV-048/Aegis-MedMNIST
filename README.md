# Latent-Guard: Manifold-Based OOD Detection for MedMNIST
Developed by: Ayaan Akhter (Reg No: 23BAI10476)
Institution: VIT Bhopal University

## Project Summary
Clinical AI models often fail by providing high-confidence predictions for data they weren't trained to handle (Out-of-Distribution samples). Latent-Guard is a safety layer designed to flag these anomalies. It uses a frozen Vision Transformer (ViT-B/16) backbone to extract latent features and a symmetric bottleneck decoder to measure reconstruction fidelity.

## Technical Architecture
The model utilizes a pre-trained ViT-B/16 (ImageNet-1K weights) as a feature extractor. The classification head is removed, and a custom decoder is trained to map the 768-dimensional latent vector back to the learned manifold of the target distribution (ChestMNIST).

### Mathematical Logic
The system maps an image $x$ to a latent vector $z \in \mathbb{R}^{768}$. The decoder $D$ then attempts to reconstruct this vector. The Anomaly Score is defined as the Mean Squared Error (MSE):

$$\text{Score}(x) = \frac{1}{768} \sum_{i=1}^{768} (z_i - \hat{z}_i)^2$$

Where $z = E(x)$ and $\hat{z} = D(E(x))$.

## Implementation Details
- Encoder: `vit_b_16` (Frozen)
- Decoder: 2-layer Linear Bottleneck (1024 hidden units, 0.3 Dropout)
- Training: ChestMNIST (Radiographs), 10 Epochs, Adam Optimizer (LR: 1e-4)

## Validation Results (Captured March 31, 2026)
| Dataset Category | Mean MSE Score | System Verdict |
| :--- | :--- | :--- |
| Chest X-Ray (Target) | 0.007831 | ACCEPTED |
| Blood Cell (OOD) | 0.281774 | REJECTED |
| Gaussian Noise | 0.189520 | REJECTED |

## CLI Usage
To run a diagnostic test on a specific image, use the main.py script:

```bash
# Test a valid Chest X-ray
python main.py --image test_samples/chest_sample.png

# Test a Blood cell anomaly
python main.py --image test_samples/blood_sample.png