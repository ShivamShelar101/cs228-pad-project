"""Kiosk Guard backend checks with tiny stand-in models (no trained checkpoints needed).

    pip install pytest httpx && python -m pytest tests
"""
import base64
import importlib.util
import io
import json
import shutil
from pathlib import Path

import onnx
import pytest
from fastapi.testclient import TestClient
from onnx import TensorProto, helper
from PIL import Image

MAIN = Path(__file__).parent.parent / "app" / "backend" / "main.py"


def constant_model(path, logit):
    """An ONNX model with the real input/output names that always returns `logit`."""
    graph = helper.make_graph(
        [helper.make_node("Constant", [], ["logit"], value=helper.make_tensor("v", TensorProto.FLOAT, [1], [logit]))],
        "g", [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 224, 224])],
        [helper.make_tensor_value_info("logit", TensorProto.FLOAT, [1])])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8), str(path))


def client(tmp_path, thresholds):
    shutil.copy(MAIN, tmp_path / "main.py")
    for name in ("baseline", "hardened"):
        constant_model(tmp_path / f"model_{name}.onnx", 0.4055)   # P(live) = 0.60
    if thresholds:
        (tmp_path / "thresholds.json").write_text(json.dumps(thresholds))
    spec = importlib.util.spec_from_file_location("kiosk_main", tmp_path / "main.py")
    mod = importlib.util.module_from_spec(spec)
    mod.__dict__["__name__"] = "kiosk_main"
    import sys
    sys.modules["kiosk_main"] = mod
    spec.loader.exec_module(mod)
    return TestClient(mod.app)


def png():
    buf = io.BytesIO()
    Image.new("RGB", (32, 32)).save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def test_each_model_uses_its_own_threshold(tmp_path):
    r = client(tmp_path, {"baseline": 0.3528, "hardened": 0.7499}).post("/verify", json={"image_b64": png()}).json()
    assert r["models"]["baseline"]["is_live"] is True     # 0.60 >= 0.3528
    assert r["models"]["hardened"]["is_live"] is False    # 0.60 <  0.7499
    assert r["is_live"] is False                          # the hardened model decides


def test_default_threshold_without_file(tmp_path):
    r = client(tmp_path, None).post("/verify", json={"image_b64": png()}).json()
    assert r["is_live"] is True and r["threshold"] == 0.5


@pytest.mark.parametrize("bad", ["bm90IGFuIGltYWdl", "%%%"])
def test_unreadable_image_is_a_clear_error(tmp_path, bad):
    assert client(tmp_path, None).post("/verify", json={"image_b64": bad}).status_code == 400
