"""
bilstm_ablation.py — Which BiLSTM design generalises to new cameras?
=====================================================================
Runs ``train_bilstm.py`` (leave-one-video-out CV) for several configurations
and collects the pooled CV scores, with 95% track-bootstrap CIs, into
``models/experiments/bilstm_ablation.json``.

    python experiments/bilstm_ablation.py          # ~10-20 min on a laptop GPU

Note: the shipped configuration (config.py) was chosen with these CV scores,
so its CV score is slightly optimistic (model selection on the same folds).
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as cfg  # noqa: E402

CONFIGS = {
    "plain, mirror aug, hidden 128": ["--no-residual", "--augment", "mirror", "--hidden", "128"],
    "residual, rotate aug, hidden 32": ["--hidden", "32"],
    "residual, rotate aug, hidden 64 (shipped)": ["--hidden", "64"],
    "residual, rotate aug, hidden 128": ["--hidden", "128"],
}


def main():
    out_dir = cfg.MODELS_DIR / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    with tempfile.TemporaryDirectory() as td:
        for name, extra in CONFIGS.items():
            print(f"\n=== {name}", flush=True)
            m = Path(td) / "m.json"
            cmd = [sys.executable, str(ROOT / "train_bilstm.py"), "--save", str(Path(td) / "w.pt"),
                   "--metrics", str(m), *extra]
            subprocess.run(cmd, cwd=ROOT, check=True)
            rep = json.loads(m.read_text())
            results[name] = {"args": extra,
                             "cv_pooled": rep["cross_validation"]["pooled"],
                             "final_val": rep["final_model"]["val"]}
            p = results[name]["cv_pooled"]
            print(f"    CV ADE {p['bilstm']['ade']:.2f} (const-vel {p['constant_velocity']['ade']:.2f}), "
                  f"diff CI {p['ci95_track_bootstrap']['ade_difference']}", flush=True)
    path = out_dir / "bilstm_ablation.json"
    path.write_text(json.dumps(results, indent=2))
    print(f"\n-> {path}")


if __name__ == "__main__":
    main()
