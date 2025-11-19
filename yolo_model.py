from ultralytics import YOLO
import matplotlib.pyplot as plt

# # Load the YOLO11 model
model = YOLO("yolo11s-seg.pt")

# # Export the model to TFLite format
# model.export(format="tflite")  # creates 'yolo11n_float32.tflite'

# # Load the exported TFLite model
# tflite_model = YOLO("yolo11s-seg_saved_model/yolo11s-seg_float32.tflite")

# Run inference
results = model("Screenshot from 2025-11-17 12-31-07.png")
result = results[0]

print(result)

# Show or save the image
result.show()  # if you have a GUI
result.save(filename="tflite_result.jpg")

plt.imshow(result.plot())
plt.axis("off")
plt.show()
