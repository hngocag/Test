"""Read-only registry for the six approved OULAD demo models."""

from dataclasses import dataclass
from hashlib import file_digest
import json
from pathlib import Path
from types import MappingProxyType

import pandas as pd

METRICS = {"average_precision": "AP", "recall_top10": "Recall@Top10%",
           "recall_top20": "Recall@Top20%", "brier_score": "Brier score"}

ROOT = Path(__file__).resolve().parents[1]
REPRO = "results/reproducibility/"
ERRORS = "results/error_analysis/"
LOCK = REPRO + "k21_reproducibility_lock_manifest_v3.csv"
LOCK_SHA = "f5b7143326b02a72440059f6a0b7161f4708cc2b28704209be91535062373453"
DEFAULT_MODELS = {4: "C_W4_SQ02_H16_S42", 8: "C_W8_SQ01_H32_S42"}
APPROVED = {
    "C_W4_B_BL01_03": (4, "BL01"),
    DEFAULT_MODELS[4]: (4, "SQ02"),
    "C_W4_IMP01_SQ02_H16_S42": (4, "SQ02"),
    "C_W8_A_BL03_02": (8, "BL03"),
    DEFAULT_MODELS[8]: (8, "SQ01"),
    "C_W8_IMP01_SQ01_H32_S42": (8, "SQ01"),
}


class DemoError(ValueError):
    """A public-safe error without identifiers or file contents."""


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_csv(path, **kwargs):
    return pd.read_csv(path, encoding="utf-8-sig", **kwargs)


@dataclass(frozen=True)
class ModelSpec:
    run_id: str
    horizon: int
    architecture: str
    threshold: float
    threshold_text: str
    checkpoint_sha256: str
    features: tuple
    model_features: tuple
    input_path: str
    sequence: bool
    default: bool
    run: object


class Registry:
    def __init__(self, root=ROOT):
        self.root = Path(root).resolve()
        self._hashes = {LOCK: LOCK_SHA}
        manifest = read_csv(self.source(LOCK))
        for row in manifest.itertuples(index=False):
            self._register(row.relative_path, row.sha256)
        self._trust_tables = [
            LOCK, REPRO + "k21_dependency_index.csv", REPRO + "k21_r3_source_index.csv",
            REPRO + "k21_r3_execution_plan.csv", REPRO + "k21_demo_handover.csv",
            "results/ablation/k18_test_evaluation_plan.csv",
            "results/evaluation/k19_test_locked_result_index.csv",
            ERRORS + "k20_error_lock_manifest.csv",
        ]
        for filename, column in [
            (self._trust_tables[1], "expected_sha256"),
            (self._trust_tables[2], "sha256"),
        ]:
            for row in read_csv(self.source(filename)).to_dict("records"):
                if row["status"] == "DIRECT_VERIFIED":
                    self._register(row["relative_path"], row[column])
        errors = read_csv(self.source(self._trust_tables[-1])).set_index("relative_path")
        for name in ("k20_case_index.csv", "internal/k20_case_private_mapping.csv"):
            filename = ERRORS + name
            self._register(filename, errors.loc[filename, "sha256"])
        self.models = MappingProxyType(self._build_models())

    def _register(self, name, sha):
        if self._hashes.setdefault(name, sha) != sha:
            raise DemoError("Nguồn khóa có fingerprint mâu thuẫn.")

    def source(self, name):
        rel = Path(name)
        path = (self.root / rel).resolve()
        if rel.is_absolute() or not path.is_relative_to(self.root) or name not in self._hashes:
            raise DemoError("Nguồn nằm ngoài phạm vi đã khóa.")
        if not path.is_file():
            raise DemoError("Thiếu tệp nguồn đã khóa.")
        if digest(path) != self._hashes[name]:
            raise DemoError("SHA-256 nguồn không khớp bản khóa.")
        return path

    def verify_registry(self):
        for name in self._trust_tables:
            self.source(name)

    def get(self, run_id, horizon):
        spec = self.models.get(run_id)
        if spec is None or spec.horizon != horizon:
            raise DemoError("Mô hình không thuộc mốc dự báo đã chọn.")
        return spec

    def _build_models(self):
        plan = read_csv(self.source(self._trust_tables[3]), dtype={"threshold_locked": str}).set_index("run_id", verify_integrity=True)
        handover = read_csv(self.source(self._trust_tables[4]), dtype={"threshold_locked": str}).set_index("run_id", verify_integrity=True)
        runs = read_csv(self.source(self._trust_tables[5]), dtype={"notebook": str, "threshold_fixed": str}).set_index("run_id", verify_integrity=True)
        test = read_csv(self.source(self._trust_tables[6]), dtype={"locked_threshold": str}).set_index("run_id", verify_integrity=True)
        if set(plan.index) != set(handover.index) or set(plan.index) != set(APPROVED):
            raise DemoError("Danh sách mô hình bàn giao không khớp phạm vi.")
        result = {}
        for rid, (horizon, arch) in APPROVED.items():
            p, h, r, t = plan.loc[rid], handover.loc[rid], runs.loc[rid], test.loc[rid]
            threshold = float(p.threshold_locked)
            if not (
                p.horizon == h.horizon == r.horizon == t.horizon == horizon
                and p.protocol == r.protocol == t.protocol == "C"
                and p.seed == r.seed == t.seed == 42
                and p.architecture == r.architecture == arch and t.lock_status == "LOCKED"
                and p.threshold_locked == h.threshold_locked == r.threshold_fixed == t.locked_threshold
                and 0 <= threshold <= 1 and p.classification_rule == r.classification_rule == "p >= threshold"
                and p.checkpoint_path == h.checkpoint_path == r.checkpoint_path == t.checkpoint_reference
                and r.checkpoint_sha256 == t.checkpoint_sha256 == self._hashes[r.checkpoint_path]
                and p.preprocessor_id == h.preprocessor_id == r.preprocessing_id == t.preprocessing_id
                and p.ordered_raw_features == h.ordered_raw_features
                and p.ordered_model_features == h.ordered_model_features
            ):
                raise DemoError("Cấu hình mô hình bàn giao không khớp nguồn khóa.")
            result[rid] = ModelSpec(
                rid, horizon, arch, threshold, p.threshold_locked, r.checkpoint_sha256,
                tuple(json.loads(p.ordered_raw_features)), tuple(json.loads(p.ordered_model_features)),
                p.input_path, r.input_kind == "WEEKLY_SEQUENCE", rid == DEFAULT_MODELS[horizon],
                MappingProxyType({**r.to_dict(), "run_id": rid}),
            )
        return result
