<<<<<<< HEAD
# Age & Gender Prediction Web App (MobileNetV2)

Production-ready AI web app to predict Gender (Male/Female) and Age Range from an image.

- Backbone: MobileNetV2 (transfer learning)
- Tasks: Gender (binary), Age Range (multi-class)
- Inference backends:
  - MobileNetV2 (requires a trained checkpoint)
  - InsightFace (zero-training, pretrained; optional for instant results)
- Face detection: MediaPipe (fallback to OpenCV Haar)
- Frontend: Streamlit (with camera capture)

## Quick start

1) Create venv and install deps
```
python -m venv .venv
. .venv/Scripts/Activate.ps1
pip install -r requirements.txt
```

2) Run the app
```
streamlit run app.py
```

3) In the sidebar, choose a backend:
- InsightFace: works immediately (downloads lightweight ONNX on first run)
- MobileNet (checkpoint): load your trained checkpoint (see Training)

## Training (optional but recommended)
Prepare UTKFace under `data/UTKFace` (images named like `age_gender_*.jpg`). Then:
```
python train.py --data-dir ./data/UTKFace --epochs 10 --batch-size 64 --lr 3e-4 --checkpoint-dir ./checkpoints --pretrained 1 --num-workers 0
```
This trains both heads. For quick results, train fewer epochs or only the heads with `--freeze-backbone`.

## CLI inference
```
python infer.py --image path/to.jpg --checkpoint ./checkpoints/best.pt
```

## Notes
- Age ranges (default): [0–10, 11–20, 21–30, 31–40, 41–50, 51–60, 61–80, 81+]
- You can edit ranges in `src/agegender/labels.py`.
=======
# ML_age_gender_prediction
>>>>>>> 32b997af8025de72a9d56288ff8936783af41d6f
