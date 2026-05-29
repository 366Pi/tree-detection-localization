from ultralytics import YOLO

model = YOLO("yolov8n.pt")
model.train(
    data="data.yaml",
    epochs=100,
    imgsz=640,
    batch=8,
    patience=40,
    name="sapling_detector",
    hsv_h=0.01,
    hsv_s=0.4,
    hsv_v=0.2,
    degrees=5,
    translate=0.05,
    scale=0.2,
    fliplr=0.5,
    mosaic=0.1,
    mixup=0.0,
    cache=False,
    save=True,
    save_period=10,
    val=True,
    plots=True,
)