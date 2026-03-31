import torch
import torch.nn as nn
import torchvision.models as tv_models

class AegisNet(nn.Module):
    """
    Aegis-MedMNIST: A hierarchical manifold protection layer.
    Utilizes Swin Transformer V2 (Tiny) for robust feature extraction
    and a reconstruction bottleneck for OOD detection.
    """
    def __init__(self):
        super(AegisNet, self).__init__()
        # Using a frozen Swin Transformer V2 (Tiny) for modern, window-based feature extraction
        self.feature_extractor = tv_models.swin_v2_t(weights='IMAGENET1K_V1')
        self.feature_extractor.head = nn.Identity() 
        
        # Freeze parameters to safeguard the pre-trained hierarchical manifold
        for parameter in self.feature_extractor.parameters():
            parameter.requires_grad = False
            
        # Reconstruction logic: Mapping clinical space back to the learned manifold
        self.manifold_decoder = nn.Sequential(
            nn.Linear(768, 1024),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(1024, 768)
        )

    def forward(self, input_tensor):
        # hierarchical latent vector extraction
        latent_z = self.feature_extractor(input_tensor)
        # Attempt recovery via the learned bottleneck
        reconstruction_z = self.manifold_decoder(latent_z)
        return reconstruction_z, latent_z