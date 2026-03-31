import argparse
import torch
import torchvision.transforms as T
from PIL import Image
from model import LatentGuard

def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True, help="Path to image")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = LatentGuard().to(device).eval()

    # Pre-processing 
    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    img = Image.open(args.image).convert('RGB')
    img_t = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        rec, lat = model(img_t)
        # Calculate the Anomaly Score (MSE)
        score = torch.mean((rec - lat)**2).item()

    print(f"\n--- Latent-Guard Analysis ---")
    print(f"MSE Score: {score:.6f}")
    # Threshold based on results 
    if score > 0.05:
        print("VERDICT: [REJECTED] - Out-of-Distribution/Anomalous Data")
    else:
        print("VERDICT: [ACCEPTED] - Normal Distribution")

if __name__ == "__main__":
    run()