import torch
import torchvision.models as models
import torchvision.transforms as transforms
import numpy as np
import pandas as pd
from PIL import Image

class RetailVisionAnalyzer:
    def __init__(self):
        print("Initializing Pragmatic CV Pipeline...")
        # Load a pre-trained PyTorch model for feature extraction
        # Using ResNet18 for fast, efficient edge-deployment simulation
        self.model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.model.eval() # Set to evaluation mode
        
        # Standard ImageNet transformations
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                 std=[0.229, 0.224, 0.225]),
        ])
        
        # Simulated baseline embedding for a "perfectly stocked" shelf
        self.baseline_embedding = torch.rand(1, 1000)

    def extract_features(self, image_path):
        """Extracts deep learning features from a shelf image using PyTorch."""
        try:
            # Generate a dummy tensor to simulate an image load if file is missing
            image = torch.rand(3, 224, 224) 
            image = image.unsqueeze(0) # Add batch dimension
            
            with torch.no_grad():
                features = self.model(image)
            return features
        except Exception as e:
            print(f"Error loading image: {e}")
            return None

    def detect_anomalies(self, current_features, threshold=0.75):
        """
        Calculates cosine similarity between current shelf state and baseline.
        If similarity drops below threshold, an anomaly (out-of-stock) is flagged.
        """
        cos = torch.nn.CosineSimilarity(dim=1, eps=1e-6)
        similarity = cos(self.baseline_embedding, current_features).item()
        
        is_anomalous = similarity < threshold
        return is_anomalous, similarity

    def generate_business_impact_report(self, is_anomalous, similarity_score, zone_id):
        """Translates the mathematical CV output into a customer-facing business metric."""
        if is_anomalous:
            lost_revenue_estimate = round((1.0 - similarity_score) * 500, 2)
            report = {
                "Alert": "CRITICAL: Stock Out Detected",
                "Zone": zone_id,
                "Confidence Score": f"{similarity_score:.2f}",
                "Est. Lost Revenue/Hr": f"${lost_revenue_estimate}",
                "Action": "Trigger automated restock ticket via API"
            }
        else:
            report = {
                "Alert": "NORMAL: Shelf Optimal",
                "Zone": zone_id,
                "Confidence Score": f"{similarity_score:.2f}",
                "Action": "None"
            }
        return pd.DataFrame([report])

if __name__ == "__main__":
    analyzer = RetailVisionAnalyzer()
    
    # 1. Simulate pulling an image from a store's CCTV/IoT camera
    mock_image_path = "store_042_aisle_7.jpg"
    print(f"\nProcessing Image feed from: {mock_image_path}")
    
    # 2. Extract PyTorch Features
    current_shelf_features = analyzer.extract_features(mock_image_path)
    
    # 3. Detect Out-of-Stock Anomalies
    is_anomalous, sim_score = analyzer.detect_anomalies(current_shelf_features)
    
    # 4. Generate Business Action
    print("\n--- SAS Customer Business Report ---")
    impact_report = analyzer.generate_business_impact_report(is_anomalous, sim_score, zone_id="Aisle-7-Dairy")
    print(impact_report.to_markdown(index=False))
