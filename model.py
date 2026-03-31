import torch
import torch.nn as nn
import torchvision.models as models

class LatentGuard(nn.Module):
    def __init__(self, device="cpu"):
        super().__init__()
        self.device = device
        self.encoder = models.vit_b_16(weights='IMAGENET1K_V1').to(device)
        self.encoder.heads = nn.Identity() 
        for param in self.encoder.parameters(): 
            param.requires_grad = False
        
        self.decoder = nn.Sequential(
            nn.Linear(768, 1024),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(1024, 768)
        ).to(device)

    def forward(self, x):
        latent = self.encoder(x)
        reconstruction = self.decoder(latent)
        return reconstruction, latent