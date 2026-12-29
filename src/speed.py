"""Measure inference speed of single models and ensembles. Run it on an idle GPU."""
import csv
import statistics
import time
from pathlib import Path

import timm
import torch

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "resnet50": "resnet50.a1_in1k",
    "swin_t": "swin_tiny_patch4_window7_224.ms_in1k",
    "maxvit_t": "maxvit_tiny_tf_224.in1k",
}
SYSTEMS = [
    ("resnet50",), ("swin_t",), ("maxvit_t",),
    ("resnet50", "swin_t"), ("resnet50", "maxvit_t"), ("maxvit_t", "maxvit_t"),
    ("resnet50", "swin_t", "maxvit_t"),
]
WARMUP, REPEATS = 20, 100

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU")
torch.backends.cudnn.benchmark = True


def build(name):  # speed does not depend on the weight values, so random weights are fine
    return timm.create_model(MODELS[name], pretrained=False, num_classes=250).to(device).eval()


@torch.inference_mode()
def milliseconds(nets, batch):
    """Median time for one batch. Ensemble members run one after the other."""
    x = torch.randn(batch, 3, 224, 224, device=device)
    times = []
    for i in range(WARMUP + REPEATS):
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.autocast(device.type, torch.float16, enabled=device.type == "cuda"):
            sum(net(x).float().softmax(1) for net in nets)
        if device.type == "cuda":
            torch.cuda.synchronize()
        if i >= WARMUP:
            times.append(1000 * (time.perf_counter() - start))
    return statistics.median(times)


rows = []
for system in SYSTEMS:
    nets = [build(name) for name in system]
    single, batch = milliseconds(nets, 1), milliseconds(nets, 32)
    params = sum(p.numel() for net in nets for p in net.parameters()) / 1e6
    rows.append({"system": " + ".join(system), "params_M": f"{params:.1f}",
                 "ms_per_image_batch1": f"{single:.1f}", "images_per_s_batch32": f"{32000 / batch:.0f}"})
    print(f"{rows[-1]['system']:32} {params:5.1f} M  {single:6.1f} ms per image  {32000 / batch:6.0f} images/s", flush=True)

(ROOT / "results/tables").mkdir(parents=True, exist_ok=True)
with open(ROOT / "results/tables/speed.csv", "w", newline="") as fh:
    writer = csv.DictWriter(fh, rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)