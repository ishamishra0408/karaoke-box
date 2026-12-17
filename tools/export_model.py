"""Convert Demucs (htdemucs) to the file the public website runs in the browser.

Only the network is converted. The spectrogram, scaling and inverse are done in
web/js/separate.js. Transformer weights are stored in 8 bits and the rest in 16,
which takes the file from 174 MB to about 55 MB. The maths stays in 32 bits.

    uv pip install --python .venv/bin/python onnx
    .venv/bin/python tools/export_model.py
"""
import inspect
import tempfile
import textwrap
from pathlib import Path

import demucs.htdemucs as source
import numpy as np
import onnx
import torch
from demucs.pretrained import get_model
from onnx import TensorProto, helper, numpy_helper

OUT = Path(__file__).parent.parent / "web" / "model" / "htdemucs.onnx"


class Core(torch.nn.Module):
    """HTDemucs.forward without the spectrogram steps at either end."""

    def __init__(self, net):
        super().__init__()
        self.net = net
        code = textwrap.dedent(inspect.getsource(source.HTDemucs.forward))
        middle = code[code.index("    # okay, this is a giant mess"):code.index("    # Let's make sure we used all")]
        names = dict(vars(source))
        exec("def core(self, x, xt):\n    B, C, Fq, T = x.shape\n" + middle +
             "    S = len(self.sources)\n    return x.view(1, S, 4, Fq, T), xt.view(1, S, 2, -1)\n", names)
        self.core = names["core"]

    def forward(self, x, xt):
        return self.core(self.net, x, xt)


def shrink(model):
    """Store big weights in fewer bits and turn them back into 32-bit numbers on load."""
    for node in [n for n in model.graph.node if n.op_type == "Constant"]:
        value = node.attribute[0].t
        if numpy_helper.to_array(value).size > 256:
            value.name = node.output[0]
            model.graph.initializer.append(value)
            model.graph.node.remove(node)
    users = {}
    for node in model.graph.node:
        for at, name in enumerate(node.input):
            users.setdefault(name, []).append((node.op_type, at))
    weights, restore = [], []
    for item in model.graph.initializer:
        v = numpy_helper.to_array(item)
        ops = {op for op, _ in users.get(item.name, [])}
        if v.dtype != np.float32 or v.size <= 256:
            weights.append(item)
        elif v.ndim == 2 and v.size > 4096 and ops <= {"MatMul", "Gemm"}:
            axis = 1 if ops == {"MatMul"} else 0    # one scale per output
            scale = np.maximum(np.abs(v).max(1 - axis), 1e-9) / 127
            small = np.clip(np.round(v / (scale if axis else scale[:, None])), -127, 127).astype(np.int8)
            names = [item.name + end for end in ("_q", "_s", "_z")]
            for name, a in zip(names, (small, scale.astype(np.float32), np.zeros(scale.size, np.int8))):
                weights.append(numpy_helper.from_array(a, name))
            restore.append(helper.make_node("DequantizeLinear", names, [item.name], axis=axis))
        else:
            weights.append(numpy_helper.from_array(v.astype(np.float16), item.name + "_h"))
            restore.append(helper.make_node("Cast", [item.name + "_h"], [item.name], to=TensorProto.FLOAT))
    nodes = list(model.graph.node)
    del model.graph.initializer[:], model.graph.node[:]
    model.graph.initializer.extend(weights)
    model.graph.node.extend(restore + nodes)
    return model


if __name__ == "__main__":
    torch.backends.mha.set_fastpath_enabled(False)
    net = get_model("htdemucs").models[0].eval().float()
    samples = int(net.segment * net.samplerate)
    inputs = torch.randn(1, 4, 2048, 336), torch.randn(1, 2, samples)
    with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
        path = f"{tmp}/core.onnx"
        torch.onnx.export(Core(net), inputs, path, opset_version=17, dynamo=False,
                          input_names=["x", "xt"], output_names=["f", "t"])
        model = shrink(onnx.load(path))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUT)
    print(f"{OUT.name}: {OUT.stat().st_size / 1e6:.0f} MB, {samples} samples per piece")
