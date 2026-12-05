"""Select spatial force calibration using only the training and validation indenters."""

from jaw_eval import report
from jaw_portable import load_features
from sklearn.decomposition import PCA
from sklearn.kernel_approximation import Nystroem
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
import numpy as np
import json
import joblib
from pathlib import Path


if __name__ == "__main__":
    _, x, y = load_features("train")
    _, v, t = load_features("dev")
    best = json.loads(Path("jaw-selection.json").read_text())
    bestv = min(best["devMAE"].values())
    for gamma in [0.0003, 0.001, 0.003, 0.01]:
        m = make_pipeline(
            StandardScaler(),
            PCA(n_components=64, random_state=17),
            Nystroem(gamma=gamma, n_components=1000, random_state=33),
            Ridge(alpha=0.06),
        )
        m.fit(x, y)
        r = report(t, np.maximum(0, m.predict(v)))
        key = f"spatial-{gamma}"
        best["devMAE"][key] = r["mae"]
        print(key, r, flush=True)
        if r["mae"] < bestv:
            joblib.dump(m, "jaw-calibration.joblib", compress=3)
            best["selected"] = key
            bestv = r["mae"]
    Path("jaw-selection-final.json").write_text(json.dumps(best, indent=2))
