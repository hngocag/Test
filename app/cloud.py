"""Public app using numeric exports from the local models."""
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pandas as pd
import streamlit as st

from app import screens
from app.config import APPROVED, ROOT, DemoError
from recurrent import predict, parameters, sigmoid

DATA = ROOT / "data" / "cloud"
PAGES = {
    "Tổng quan": screens.overview,
    "Dự báo cá nhân": screens.individual,
    "Dự báo nhóm": screens.group,
    "Giải thích dự báo": screens.explain,
    "Kết quả thực nghiệm": screens.experiments,
    "Hướng dẫn sử dụng": screens.help_screen,
}


@dataclass(frozen=True)
class Prediction:
    demo_id: str
    horizon: int
    run_id: str
    risk_probability: float
    threshold_exact: str
    alert: bool
    input_status: str = "Hợp lệ"
    source: str = "Mô hình K21 · NumPy"


def forest(x, a):
    # Child offsets are local to each tree in the concatenated forest.
    roots = a["roots"]
    nodes = roots.copy()
    x = x.astype(np.float32)
    while True:
        active = a["children_left"][nodes] >= 0
        if not active.any():
            return float(a["leaf"][nodes].mean())
        idx = nodes[active]
        left = x[a["feature"][idx]] <= a["threshold"][idx]
        nodes[active] = roots[active] + np.where(left, a["children_left"][idx], a["children_right"][idx])


class CloudDemo:
    def __init__(self):
        with np.load(DATA / "models.npz", allow_pickle=False) as archive:
            self.a = dict(archive)
        self.models = {run: SimpleNamespace(horizon=w, architecture=arch)
                       for run, (w, arch) in APPROVED.items()}

    def get(self, run, horizon):
        if run not in self.models or self.models[run].horizon != horizon:
            raise DemoError("Hãy chọn lại mô hình đúng mốc.")
        return self.models[run]

    def catalog(self, w):
        return self.a[f"aliases{w}"].tolist()

    def inputs(self, spec, aliases):
        w = spec.horizon
        idx = [self.catalog(w).index(alias) for alias in aliases]
        x = np.zeros((len(idx), w, 7))
        x[:, :, [1, 3, 4]] = self.a[f"weekly{w}"][idx]
        return x, self.a[f"observed{w}"][idx]

    def predict_one(self, run, horizon, alias):
        spec = self.get(run, horizon)
        i = self.catalog(horizon).index(alias)
        a = self.a
        if spec.architecture == "BL01":
            value = float(sigmoid(a["tabular4"][i] @ a["coef"] + a["bias"]))
        elif spec.architecture == "BL03":
            value = forest(a["tabular8"][i], a)
        else:
            mask = a[f"observed{horizon}"][i]
            value = predict(a[f"input{horizon}"][i][mask], run, parameters())
        threshold = str(a[run].item())
        if not 0 <= value <= 1:
            raise DemoError("Điểm ngoài phạm vi hợp lệ.")
        return Prediction(alias, horizon, run, value, threshold, value >= float(threshold))

    def predict_batch(self, run, horizon, aliases):
        if not aliases:
            raise DemoError("Vui lòng chọn ít nhất một mã hồ sơ.")
        return [self.predict_one(run, horizon, alias) for alias in aliases]

    def split_summary(self):
        return pd.read_csv(DATA / "splits.csv")

    def experiments(self):
        return tuple(pd.read_csv(DATA / f"{name}.csv") for name in ("validation", "test", "hypotheses"))

    def explanation(self, alias, horizon, run):
        spec = self.get(run, horizon)
        kind = "logit" if spec.architecture == "BL01" else "temporal"
        frame = pd.read_csv(DATA / f"{kind}.csv")
        return kind, frame.loc[(frame.alias == alias) & (frame.run == run)].drop(columns=["alias", "run"])


@st.cache_resource
def load_demo():
    return CloudDemo()


def main():
    st.sidebar.title("GD01 · OULAD")
    page = st.sidebar.radio("Điều hướng", list(PAGES), key="navigation")
    st.sidebar.caption("Demo nghiên cứu · Dữ liệu lịch sử")
    st.title("Cảnh báo sớm nguy cơ không hoàn thành học phần")
    demo = load_demo()
    try:
        PAGES[page](demo, demo, demo, demo)
    except DemoError as exc:
        st.error(str(exc))
