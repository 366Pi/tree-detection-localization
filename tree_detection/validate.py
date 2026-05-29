from ultralytics import YOLO

# Load trained model
model = YOLO(
    r"runs/detect/sapling_detector_v1-3/weights/best.pt"
)

# Run validation on val set
metrics = model.val(
    data="data.yaml",
    imgsz=640,
    conf=0.3,
    iou=0.5,
    plots=True
)

print("\n" + "="*50)
print("VALIDATION RESULTS")
print("="*50)
print(f"mAP50:        {metrics.box.map50:.4f}")
print(f"mAP50-95:     {metrics.box.map:.4f}")
print(f"Precision:    {metrics.box.mp:.4f}")
print(f"Recall:       {metrics.box.mr:.4f}")
print("="*50)

# Interpretation
print("\nINTERPRETATION:")
if metrics.box.map50 >= 0.8:
    print("Excellent - Model is performing very well")
elif metrics.box.map50 >= 0.6:
    print("Good - Model is usable, keep iterating")
elif metrics.box.map50 >= 0.4:
    print("Fair - More training data needed")
else:
    print("Poor - Check your labels and dataset quality")
