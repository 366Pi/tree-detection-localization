from ultralytics import YOLO
import os
import cv2

# Load best model
model = YOLO(r"weights\best.pt")

# Test image path
test_image = r"D:\tree_detection\test_images"

# Run prediction
results = model.predict(
    source=test_image,
    conf=0.25,
    save=True,
    name="predictions"
)

# Print detections
for result in results:
    boxes = result.boxes
    print(f"\nImage: {os.path.basename(test_image)}")
    print(f"Trees detected: {len(boxes)}")

    if len(boxes) == 0:
        print("  No trees detected!")
    else:
        for i, box in enumerate(boxes):
            conf  = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            print(f"  Tree {i+1}: confidence={conf:.2f} | box=[{x1},{y1},{x2},{y2}]")

# Open the saved output image automatically
output_path = r"D:\tree_detection\runs\detect\predictions"
for f in os.listdir(output_path):
    if f.endswith(('.jpg', '.png', '.jpeg')):
        img_path = os.path.join(output_path, f)
        print(f"\nOpening output: {img_path}")
        os.startfile(img_path)  # Opens in default Windows image viewer
        break

print(f"\nOutput saved to: runs/detect/predictions/")