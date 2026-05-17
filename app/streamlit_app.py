from __future__ import annotations

from pathlib import Path

import streamlit as st
from PIL import Image
from ultralytics import YOLO


st.set_page_config(page_title="YOLOv8 Object Detection Demo", layout="wide")
st.title("YOLOv8 Custom Object Detection")
st.caption("Upload an image and run inference with your fine-tuned model.")

weights_default = "runs/train/custom_yolov8/weights/best.pt"
weights_path = st.text_input("Path to model weights (.pt)", value=weights_default)
conf = st.slider("Confidence threshold", min_value=0.05, max_value=0.95, value=0.25, step=0.05)
iou = st.slider("IoU threshold (NMS)", min_value=0.05, max_value=0.95, value=0.45, step=0.05)

uploaded = st.file_uploader("Upload image", type=["jpg", "jpeg", "png", "bmp", "webp"])

if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Input image", use_container_width=True)

    if st.button("Run Detection", type="primary"):
        model_file = Path(weights_path)
        if not model_file.exists():
            st.error(f"Weights not found: {model_file}")
        else:
            with st.spinner("Running inference..."):
                model = YOLO(str(model_file))
                results = model.predict(source=image, conf=conf, iou=iou, verbose=False)
                plotted = results[0].plot()

            st.success("Done")
            st.image(plotted, caption="Detection result", use_container_width=True)

            boxes = results[0].boxes
            st.write(f"Detections: {len(boxes) if boxes is not None else 0}")
