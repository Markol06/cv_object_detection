# CV Object Detection (YOLOv8)

Проєкт для `object detection` на кастомному датасеті з:
- transfer learning на pretrained YOLOv8
- train/validation (mAP, IoU)
- inference для image/video
- веб-демо на Streamlit

## 1. Встановлення

```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
```

## 2. CrowdHuman: підготовка датасету

### 2.1 Завантаж CrowdHuman (офіційно)

Склади файли у таку структуру:

```text
datasets/CrowdHuman/
  Images/
  annotation_train.odgt
  annotation_val.odgt
```

### 2.2 Конвертація у YOLO-формат

```bash
python src/prepare_crowdhuman.py --crowdhuman-root datasets/CrowdHuman --output-root datasets/crowdhuman_yolo
```

Після конвертації використовується конфіг:
- [data/crowdhuman_person.yaml](data/crowdhuman_person.yaml)

## 3. Train (transfer learning)

```bash
python src/train.py --data data/crowdhuman_person.yaml --weights yolov8n.pt --epochs 30 --imgsz 640 --batch 16 --device cpu --name crowdhuman_person
```

Результати тренування:
- `runs/train/crowdhuman_person/`
- ваги: `runs/train/crowdhuman_person/weights/best.pt`

## 4. Оцінка (mAP, Precision, Recall)

```bash
python src/evaluate.py --weights runs/train/crowdhuman_person/weights/best.pt --data data/crowdhuman_person.yaml --split val --device cpu
```

В консолі отримаєш:
- `mAP50`
- `mAP50-95`
- `Precision`
- `Recall`

## 5. Inference на зображенні/папці

```bash
python src/infer.py --weights runs/train/crowdhuman_person/weights/best.pt --source path/to/image_or_folder --save --device cpu
```

## 6. Inference на відео

```bash
python src/infer_video.py --weights runs/train/crowdhuman_person/weights/best.pt --source path/to/video.mp4 --device cpu
```

## 7. Web Demo (Streamlit)

```bash
streamlit run app/streamlit_app.py
```

## Корисні поради

- Якщо маєш GPU (CUDA), став `--device 0`.
- Для першого проходу можеш ставити `--epochs 10`, потім збільшити.
- Для кращої якості можна перейти з `yolov8n.pt` на `yolov8s.pt`.
