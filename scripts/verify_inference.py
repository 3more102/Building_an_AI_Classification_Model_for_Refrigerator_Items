"""Quick inference verification script."""
import sys
import os
sys.path.insert(0, r"E:\Building_an_AI_Classification_Model_for_Refrigerator_Items")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

from src.inference.predict import RefrigeratorPredictor
from PIL import Image

model_path = r"E:\Building_an_AI_Classification_Model_for_Refrigerator_Items\checkpoints\resnet50_stage2_best.keras"
predictor = RefrigeratorPredictor(model_path=model_path)
predictor.load_model()

# Create test image
img = Image.new("RGB", (224, 224), color="red")
result = predictor.predict(img, top_k=5)
print("Prediction result:")
print("  predicted_class:", result["predicted_class"])
print("  confidence:", result["confidence"])
print("  is_confident:", result["is_confident"])
print("  top_k:")
for p in result["top_k"]:
    print("    %s: %.4f" % (p["class"], p["confidence"]))
print("INFERENCE VERIFIED")
