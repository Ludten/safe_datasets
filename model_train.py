from ultralytics import YOLO

# Load model
model = YOLO("yolo11s-seg.pt")

# Train
model.train(
    task="segment",
    data="Cityscapes-1/data.yaml",
    epochs=40,
    imgsz=640,
    plots=True,
    batch=1,
)
