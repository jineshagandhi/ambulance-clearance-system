# 🚑 Real-Time Ambulance Clearance System

A computer-vision pipeline that watches a fixed traffic camera, finds the ambulance, predicts where every other vehicle will be **1 second from now**, and warns which vehicles are about to block the ambulance's path, with a risk score and ETA for each.

**YOLOv8** detection → **DeepSORT** tracking → **Attention-BiLSTM** trajectory forecasting → **corridor-blocking analysis** → **Streamlit** dashboard.

<p align="center">
  <img src="assets/demo.gif" width="480" alt="Detection, tracking and 1-second trajectory prediction at a busy junction"><br>
  <em>Detection, tracking IDs and predicted 1 s paths (orange dots) at a busy junction.</em>
</p>

<p align="center">
  <img src="assets/corridor_example.jpg" width="720" alt="Corridor projected ahead of an emergency vehicle"><br>
  <em>The corridor (blue band) starts at the emergency vehicle's front bumper and follows its heading. The vehicle was
  selected with <code>--ambulance-id</code> (see <a href="#limitations">Limitations</a>). The frame also shows the
  detector's main weakness: the queued cars inside the corridor are not detected, so no threat is raised.</em>
</p>

---

## How it works

```mermaid
flowchart LR
    V[Video frame] --> D[YOLOv8n<br/>5 classes]
    D --> T[DeepSORT<br/>IDs + class vote]
    T --> P[Attention-BiLSTM<br/>0.8 s in → 1.0 s out]
    T --> A{Ambulance<br/>confirmed?}
    P --> B[Corridor analysis<br/>risk score + ETA]
    A --> B
    B --> O[Overlay + dashboard<br/>+ suggested actions]
```

| Stage | What it does | File |
|---|---|---|
| Detect | YOLOv8n fine-tuned on UA-DETRAC plus an ambulance dataset: `bus, car, truck, van, ambulance` | `train_yolo.py` |
| Track | DeepSORT IDs; each track's class is a majority vote over the last 0.6 s. A track only becomes an **ambulance** when at least ⅓ of that window are ambulance detections with confidence ≥ 0.6 | `tracker.py` |
| Predict | Residual Attention-BiLSTM. It sees 20 samples (0.8 s) and predicts 25 (1.0 s) as a *correction on top of constant-velocity motion* | `bilstm_model.py`, `predictor.py` |
| Analyze | A corridor runs from the ambulance's front bumper along its heading. Each vehicle's current and predicted positions, widened by the vehicle's size, are scored against it. Vehicles beside or behind the ambulance are ignored | `blocking_logic.py` |
| Show | OpenCV overlay and Streamlit dashboard: threat list, corridor status, suggested actions, live FPS | `heatmap.py`, `app.py` |

**Independent of resolution and frame rate.** The videos range from 640×360 to 3840×2160 and from 24 to 50 fps.
- *Geometry* is expressed in **reference pixels**: each frame is rescaled so its longest side is 1280 px.
- *Time* is handled in **seconds**. Tracks are interpolated onto a 25 Hz grid from each video's real frame rate. Tracker age, the class-vote window and the heading window are all set in seconds.
- Unit tests check both: the same scene at 2× resolution gives the same risk, and 24, 29.97, 30 and 50 fps all resample to identical 25 Hz sequences.

---

## Results

Every number below is written by a script in this repo:

| File | Written by |
|---|---|
| [`models/yolo_metrics.json`](models/yolo_metrics.json) | `evaluate_yolo.py` |
| [`models/bilstm_metrics.json`](models/bilstm_metrics.json) | `train_bilstm.py` |
| [`models/experiments/bilstm_ablation.json`](models/experiments/bilstm_ablation.json) | `experiments/bilstm_ablation.py` |
| [`models/experiments/ambulance_gate.json`](models/experiments/ambulance_gate.json) | `experiments/ambulance_gate.py` |

### Detection (YOLOv8n)

| Evaluation set | Images | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|---|
| Merged validation split, all classes ⚠️ | 641 | 0.938 | 0.803 | 0.911 | 0.910 |
| ↳ class `ambulance` only ⚠️ | — | 0.799 | 0.560 | 0.831 | 0.753 |
| **Unseen ambulance test images** | 60 | **0.737** | **0.498** | 0.808 | 0.722 |

⚠️ The UA-DETRAC export splits individual *frames*, not *video sequences*: all 26 validation sequences also appear in training, so these numbers are optimistic. The last row uses the ambulance dataset's own test split, which is never merged into training. `evaluate_yolo.py` drops 17 of its 77 images as near-duplicates of training photos (the source dataset reuses photos across splits). Its duplicate threshold (mean difference of 12 on 32×32 grey thumbnails) was picked by eye.

### Trajectory prediction (Attention-BiLSTM)

Six fixed-camera videos, 88 tracks long enough for a full 0.8 s + 1.0 s window. Errors are in reference pixels (1280-px frame) over a 1.0 s horizon. **ADE** is the mean error over all 25 predicted steps; **FDE** is the error at the final step. The baseline is constant-velocity extrapolation on exactly the same windows.

**Main result: leave-one-video-out cross-validation.** Each camera is predicted by a model that never saw it.

| | ADE | FDE |
|---|---|---|
| Attention-BiLSTM | **8.65** | **17.69** |
| Constant velocity | 9.46 | 20.43 |
| Difference, 95% CI (bootstrap over tracks) | −1.55 … −0.21 | −4.81 … −1.15 |

That is **9% lower ADE and 13% lower FDE**, and the confidence interval of the difference excludes zero. On the track-level validation split used for early stopping (same cameras, unseen vehicles), the model is 21% / 26% better (6.42 / 13.36 vs 8.16 / 18.00). That split selected the checkpoint, so treat it as optimistic.

<details><summary>Per-video results (traffic4 and traffic5 have only 1 usable track each, so their rows are noise)</summary>

| Held-out video | Tracks | Windows | BiLSTM ADE / FDE | Const-vel ADE / FDE |
|---|---|---|---|---|
| traffic1 | 17 | 1,202 | 5.22 / 9.45 | 5.35 / 9.86 |
| traffic2 | 32 | 1,422 | 8.72 / 18.48 | 11.95 / 28.23 |
| traffic3 | 28 | 1,653 | 11.45 / 23.73 | 10.67 / 22.23 |
| traffic4 | 1 | 7 | 29.45 / 64.89 | 34.62 / 72.87 |
| traffic5 | 1 | 1 | 189.01 / 417.40 | 109.97 / 249.10 |
| traffic6 | 9 | 253 | 4.96 / 9.99 | 5.96 / 12.69 |

</details>

**Ablation** (same cross-validation, `experiments/bilstm_ablation.py`):

| Configuration | CV ADE | ADE diff. vs const-vel, 95% CI |
|---|---|---|
| Plain BiLSTM (predicts positions directly), hidden 128 | 11.48 | +0.62 … +3.57, **worse** than baseline |
| Residual + rotation augmentation, hidden 32 | 8.99 | −1.39 … +0.25 |
| **Residual + rotation augmentation, hidden 64 (shipped)** | **8.65** | **−1.55 … −0.21** |
| Residual + rotation augmentation, hidden 128 | 9.59 | −0.32 … +0.51 |

With so little data, a plain BiLSTM memorizes scene-specific paths and loses to simple physics on new cameras. Two changes made it generalize:
- **Residual output:** the network predicts only a correction to constant-velocity motion.
- **Random-rotation augmentation:** new cameras see traffic moving in any direction.

The hidden size was picked with these same CV folds, so the shipped model's CV score is slightly optimistic.

![training curves](models/training_curves.png)

### Ambulance confirmation and speed (`experiments/ambulance_gate.py`)

- **Confidence gap.** On the 60 unseen ambulance images, 82% of real ambulances get an ambulance confidence ≥ 0.6 (median 0.76). On the six stock traffic videos, which contain no ambulance at all, only 3–10% of the false "ambulance" detections reach 0.6.
- **Effect of the gate.** Frames with an ambulance at the default detection threshold: 2,642. Frames with an ambulance confirmed by the gate: 1,256. That **cuts false ambulance frames by 52%**, but they are not eliminated (see Limitations).
- **Speed.** 11–43 FPS end to end (detection + tracking + prediction + drawing) on an RTX 4050 Laptop GPU, depending on resolution and vehicle count.

---

## Limitations

This is a student prototype, not a deployable safety system.

1. **Ambulance false positives.** With 623 mostly close-up ambulance training images and no hard negatives, the detector labels red double-decker buses, white vans and some trucks as `ambulance`, sometimes with confidence above 0.8. The confirmation gate halves these but does not remove them. A real system would identify the ambulance from its GPS/V2X position, so the pipeline accepts an external ambulance ID: `--ambulance-id` in `main.py`, and a sidebar field in the app.
2. **Low detection recall on wide, out-of-domain shots.** Many small or queued vehicles are missed (see the corridor image), and two-wheelers and auto-rickshaws are not in the class list.
3. **Fixed camera only.** Trajectories are in image coordinates. `ambulance_demo.mp4` (hand-held news-style footage with frequent scene cuts) is therefore excluded from BiLSTM training and evaluation.
4. **Image-plane geometry.** There is no homography or bird's-eye view, so corridor width and length are only approximately constant with depth. No alerts are raised until the ambulance has moved far enough for its heading to be known.
5. **The risk score is a heuristic** (piecewise-linear in distance to the corridor), not a calibrated probability. Suggested signal and broadcast actions are display-only.
6. **Small trajectory dataset.** 6 fixed-camera videos, 88 usable tracks, one training seed. The confidence intervals above are wide for that reason.
7. **Detector training.** The shipped detector run was configured for 50 epochs but stopped after epoch 40 (best epoch 38). `python train_yolo.py` runs the full 50, so it will not reproduce `best.pt` bit-for-bit.

---

## Quick start

Requires Python 3.11. A CUDA GPU is recommended; CPU works but is slow.

```bash
git clone https://github.com/jineshagandhi/ambulance-clearance-system.git
cd ambulance-clearance-system
python -m venv venv
venv\Scripts\activate            # Linux/macOS: source venv/bin/activate

# 1) PyTorch for your hardware (CUDA 12.1 shown; use .../whl/cpu for CPU only)
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
# 2) everything else
pip install -r requirements.txt
```

The trained weights (`models/best.pt`, `models/bilstm.pt`) are included:

```bash
streamlit run app.py                                   # dashboard → http://localhost:8501
python main.py --source path/to/video.mp4              # OpenCV window, press q to quit
python main.py --source video.mp4 --output out.mp4 --no-show
python main.py --source video.mp4 --ambulance-id 12    # treat track #12 as the ambulance
```

Videos are not included (size and licensing). Use any fixed-camera traffic video.

### Tests

```bash
pip install pytest
pytest -q
```

42 tests cover:
- **Corridor logic:** heading, ahead/beside/behind, vehicle size, resolution invariance, heading measured in seconds.
- **Time handling:** resampling from 24/29.97/30/50 fps, gap bridging in seconds.
- **Tracker:** class vote, ambulance confirmation, frame-rate scaling, history, coasting confidence.
- **Metrics, model shapes and predictor rescaling.**
- **End-to-end:** a smoke test of the whole pipeline.

---

## Reproduce

```bash
# 0. Download both datasets from Roboflow in "YOLOv8" format into the project root:
#      UA-DETRAC-DATASET.yolov8/   https://universe.roboflow.com/rjacaac1/ua-detrac-dataset-10k/dataset/2
#      ambulance-dataset.yolov8/   https://universe.roboflow.com/srivalli-yada/ambulance-wmxl5/dataset/5
python merge_ambulance.py          # copy ambulance train/valid into UA-DETRAC as class 4
python train_yolo.py               # fine-tune YOLOv8n -> models/best.pt
python evaluate_yolo.py            # -> models/yolo_metrics.json

# put fixed-camera traffic videos in data/ (names starting with "output" are skipped)
python generate_trajectories.py    # YOLO + DeepSORT -> data/trajectories.csv
python train_bilstm.py             # CV + final model -> models/bilstm.pt, bilstm_metrics.json

python experiments/bilstm_ablation.py   # -> models/experiments/bilstm_ablation.json
python experiments/ambulance_gate.py    # -> models/experiments/ambulance_gate.json

python run_all.py                  # or: training + evaluation steps above, then the app
```

All settings live in [`config.py`](config.py). The detector's training log is in [`models/yolo_train/`](models/yolo_train/results.csv).

---

## Project structure

```
├── app.py                    Streamlit dashboard
├── main.py                   pipeline class + CLI
├── config.py                 every path, threshold and hyper-parameter
├── tracker.py                DeepSORT wrapper, class vote, ambulance confirmation
├── trajectory.py             time-based resampling and gap filling
├── bilstm_model.py           residual Attention-BiLSTM + windowed dataset
├── predictor.py              inference with resolution / frame-rate conversion
├── blocking_logic.py         corridor, risk score, ETA, suggested actions
├── heatmap.py                OpenCV overlays
├── metrics.py                ADE / FDE / constant-velocity baseline
├── merge_ambulance.py        dataset merge
├── train_yolo.py             detector training
├── evaluate_yolo.py          per-class + held-out ambulance evaluation
├── generate_trajectories.py  build trajectories.csv from videos
├── train_bilstm.py           cross-validation (+ bootstrap CIs) and final training
├── run_all.py                one-command pipeline
├── experiments/              ablation and ambulance-gate / speed benchmarks
├── models/                   weights, metrics, experiment results, curves
├── data/trajectories.csv     extracted trajectories (videos not included)
├── tests/                    pytest suite
└── assets/                   README media
```

---

## Datasets and credits

- **UA-DETRAC (Roboflow export, 10k images)**, by Roboflow user *rjacaac1*: <https://universe.roboflow.com/rjacaac1/ua-detrac-dataset-10k>. The original benchmark is by Wen et al., *"UA-DETRAC: A New Benchmark and Protocol for Multi-Object Detection and Tracking"*, CVIU 2020. Images are not included here; check the dataset's terms before redistributing.
- **Ambulance dataset** by Roboflow user *srivalli-yada* (CC BY 4.0): <https://universe.roboflow.com/srivalli-yada/ambulance-wmxl5>
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0) and [deep-sort-realtime](https://github.com/levan92/deep_sort_realtime).

> **Licence note:** Ultralytics is AGPL-3.0. This repo's own code is MIT-licensed, but anyone distributing a product built on it must also meet the AGPL terms of Ultralytics.

## Team

Group project, B.Tech CSE (AI & DS), 2026.

<!-- TODO before publishing: replace with real names, GitHub handles and contributions -->
| Member | Contribution |
|---|---|
| Jinesha Gandhi ([@jineshagandhi](https://github.com/jineshagandhi)) | _your part_ |
| _Teammate_ | _their part_ |

## License

[MIT](LICENSE) © 2026 Jinesha Gandhi and contributors
