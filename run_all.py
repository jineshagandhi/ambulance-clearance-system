"""
run_all.py — Run the whole pipeline end to end
================================================
    1. train_yolo.py             fine-tune YOLOv8n        -> models/best.pt
    2. evaluate_yolo.py          per-class metrics        -> models/yolo_metrics.json
    3. generate_trajectories.py  YOLO + DeepSORT on data/ -> data/trajectories.csv
    4. train_bilstm.py           Attention-BiLSTM         -> models/bilstm.pt
    5. streamlit run app.py      dashboard

Usage:
    python run_all.py                 # everything
    python run_all.py --skip-yolo     # reuse models/best.pt (skips steps 1-2)
    python run_all.py --skip-traj --skip-bilstm --no-app
"""

import argparse
import subprocess
import sys

import config as cfg


def run(cmd: list, desc: str) -> None:
    print(f"\n{'=' * 60}\n  STEP: {desc}\n  CMD : {' '.join(cmd)}\n{'=' * 60}\n", flush=True)
    rc = subprocess.run(cmd, cwd=str(cfg.ROOT)).returncode
    if rc != 0:
        print(f"\n[ERROR] '{desc}' failed (exit code {rc}). Fix it and re-run, "
              "or use the --skip flags.")
        sys.exit(rc)


def require(path, hint: str) -> None:
    if not path.exists():
        print(f"[ERROR] {path} not found - {hint}")
        sys.exit(1)
    print(f"[ok] {path}")


def main():
    ap = argparse.ArgumentParser(description="Run the full ambulance-clearance pipeline")
    ap.add_argument("--skip-yolo", action="store_true", help="skip YOLO training + evaluation")
    ap.add_argument("--skip-traj", action="store_true", help="skip trajectory generation")
    ap.add_argument("--skip-bilstm", action="store_true", help="skip BiLSTM training")
    ap.add_argument("--no-app", action="store_true", help="do not launch Streamlit")
    args = ap.parse_args()
    py = sys.executable

    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only"
    print(f"Python {sys.version.split()[0]} | device: {gpu}")

    if not args.skip_yolo:
        run([py, "train_yolo.py"], "Fine-tune YOLOv8n")
        run([py, "evaluate_yolo.py"], "Evaluate YOLOv8n")
    require(cfg.YOLO_WEIGHTS, "train YOLO first (omit --skip-yolo)")

    if not args.skip_traj:
        run([py, "generate_trajectories.py"], "Extract trajectories (YOLO + DeepSORT)")
    if not args.skip_bilstm:
        require(cfg.TRAJECTORIES_CSV, "run trajectory generation first (omit --skip-traj)")
        run([py, "train_bilstm.py"], "Train Attention-BiLSTM")
    require(cfg.BILSTM_WEIGHTS, "train the BiLSTM first (omit --skip-bilstm)")

    if not args.no_app:
        print("\nLaunching Streamlit - open http://localhost:8501\n", flush=True)
        subprocess.run([py, "-m", "streamlit", "run", "app.py", "--server.headless", "true"],
                       cwd=str(cfg.ROOT))
    print("\n[done]")


if __name__ == "__main__":
    main()
