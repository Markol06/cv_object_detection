# CV Object Detection (YOLOv8)

Object detection project on a custom dataset featuring:
- Transfer learning on pretrained YOLOv8
- Train/validation (mAP, IoU)
- Inference for image/video
- Web demo with Streamlit

## 1. Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 2. CrowdHuman: Dataset Preparation

### 2.1 Download CrowdHuman (official)

Place the files in the following structure:

```text
datasets/CrowdHuman/
  Images/
  annotation_train.odgt
  annotation_val.odgt
```

### 2.2 Convert to YOLO format

```bash
python src/prepare_crowdhuman.py --crowdhuman-root datasets/CrowdHuman --output-root datasets/crowdhuman_yolo
```

After conversion, the config used is:
- [data/crowdhuman_person.yaml](data/crowdhuman_person.yaml)

## 3. Train (transfer learning)

```bash
python src/train.py --data data/crowdhuman_person.yaml --weights yolov8n.pt --epochs 30 --imgsz 640 --batch 16 --device cpu --name crowdhuman_person
```

Results are saved to:
- `runs/train/crowdhuman_person/`
- Weights: `runs/train/crowdhuman_person/weights/best.pt`

## 4. Evaluation (mAP, Precision, Recall)

```bash
python src/evaluate.py --weights runs/train/crowdhuman_person/weights/best.pt --data data/crowdhuman_person.yaml --split val --device cpu
```

Outputs:
- `mAP50`
- `mAP50-95`
- `Precision`
- `Recall`

## 5. Inference on images

```bash
python src/infer.py --weights runs/train/crowdhuman_person/weights/best.pt --source path/to/image_or_folder --save --device cpu
```

## 6. Inference on video

```bash
python src/infer_video.py --weights runs/train/crowdhuman_person/weights/best.pt --source path/to/video.mp4 --device cpu
```

## 7. Web Demo (Streamlit)

```bash
streamlit run app/streamlit_app.py
```

## Tips

- If you have a GPU (CUDA), use `--device 0`.
- For a quick test run, set `--epochs 10`.
- For better accuracy, switch from `yolov8n.pt` to `yolov8s.pt`.
