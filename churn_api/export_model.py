import json
import pickle
import pickletools
import shutil
import struct
import sys
from pathlib import Path

import xgboost as xgb

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
SRC_MODEL = PROJECT / "phase3_outputs" / "final_model.pkl"
SRC_PIPELINE = PROJECT / "phase2" / "models" / "pipeline_v2.pkl"
OUT = HERE / "models"


class _BoosterStub:
    def __init__(self, *args, **kwargs):
        self.state = None

    def __setstate__(self, state):
        self.state = state


class _NoBoosterUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "xgboost.core" and name == "Booster":
            return _BoosterStub
        return super().find_class(module, name)


_NUM = {b"i": ">b", b"U": ">B", b"I": ">h", b"l": ">i", b"L": ">q", b"d": ">f", b"D": ">d"}


def _ubj_decode(buf):
    def scalar(pos, t):
        if t in _NUM:
            fmt = _NUM[t]
            n = struct.calcsize(fmt)
            return struct.unpack(fmt, buf[pos:pos + n])[0], pos + n
        if t == b"Z":
            return None, pos
        if t == b"T":
            return True, pos
        if t == b"F":
            return False, pos
        if t == b"S":
            n, pos = value(pos)
            return buf[pos:pos + n].decode("utf-8"), pos + n
        raise ValueError(f"unknown UBJSON type {t!r} at {pos - 1}")

    def value(pos):
        t = buf[pos:pos + 1]
        pos += 1
        if t == b"{":
            obj = {}
            while buf[pos:pos + 1] != b"}":
                n, pos = value(pos)
                key = buf[pos:pos + n].decode("utf-8")
                obj[key], pos = value(pos + n)
            return obj, pos + 1
        if t == b"[":
            if buf[pos:pos + 1] == b"$":
                et = buf[pos + 1:pos + 2]
                count, pos = value(pos + 3)
                out = []
                for _ in range(count):
                    v, pos = scalar(pos, et)
                    out.append(v)
                return out, pos
            if buf[pos:pos + 1] == b"#":
                count, pos = value(pos + 1)
                out = []
                for _ in range(count):
                    v, pos = value(pos)
                    out.append(v)
                return out, pos
            out = []
            while buf[pos:pos + 1] != b"]":
                v, pos = value(pos)
                out.append(v)
            return out, pos + 1
        return scalar(pos, t)

    obj, end = value(0)
    assert end == len(buf), "booster buffer not fully read"
    return obj


def _load_bundle_without_xgboost_pickle(path):
    bundle = _NoBoosterUnpickler(open(path, "rb")).load()
    data = path.read_bytes()
    raw = [arg for op, arg, _ in pickletools.genops(data) if op.name == "BINBYTES" and arg[:1] == b"{"]
    if len(raw) != 1:
        raise RuntimeError("could not find the XGBoost model inside the pickle")
    model_json = _ubj_decode(raw[0])["Model"]
    booster = xgb.Booster()
    booster.load_model(bytearray(json.dumps(model_json).encode()))
    return bundle, booster


def main():
    if not SRC_MODEL.exists():
        sys.exit(f"Not found: {SRC_MODEL}. Run the Phase 3 notebook first.")
    try:
        with open(SRC_MODEL, "rb") as f:
            bundle = pickle.load(f)
        booster = bundle["model"].get_booster()
        how = "normal pickle load"
    except Exception as exc:
        print(f"Normal load failed ({type(exc).__name__}: {exc}); reading the trees directly.")
        bundle, booster = _load_bundle_without_xgboost_pickle(SRC_MODEL)
        how = "read trees directly (pickle came from another machine)"

    clf = bundle["model"]
    try:
        params = clf.get_params()
    except Exception:
        params = dict(vars(clf))
    hyper = {k: (v.item() if hasattr(v, "item") else v) for k, v in params.items()
             if k in ("n_estimators", "max_depth", "learning_rate", "scale_pos_weight", "subsample",
                      "colsample_bytree", "min_child_weight", "reg_lambda", "reg_alpha", "gamma",
                      "objective", "eval_metric", "tree_method", "random_state") and v is not None}

    OUT.mkdir(exist_ok=True)
    booster.save_model(OUT / "final_model.json")
    info = {"model_name": bundle["model_name"], "features": list(bundle["features"]),
            "threshold": float(bundle["threshold"]), "hyperparameters": hyper,
            "source": "phase3_outputs/final_model.pkl"}
    (OUT / "model_info.json").write_text(json.dumps(info, indent=2))
    shutil.copy2(SRC_PIPELINE, OUT / "pipeline_v2.pkl")
    print(f"Exported ({how}): {info['model_name']}, threshold {info['threshold']:.4f}, {len(info['features'])} features")
    print("Now run the tests: .venv\\Scripts\\python.exe -m pytest -q")


if __name__ == "__main__":
    main()
