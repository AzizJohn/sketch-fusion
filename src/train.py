"""Train one model with one seed. Saves the best model and its val/test logits."""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from timm.optim import param_groups_weight_decay
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

ROOT = Path(__file__).resolve().parents[1]
MODELS = {  # all pretrained on ImageNet-1k at 224 px
    "resnet50": "resnet50.a1_in1k",
    "swin_t": "swin_tiny_patch4_window7_224.ms_in1k",
    "maxvit_t": "maxvit_tiny_tf_224.in1k",
}


class Sketches(Dataset):
    def __init__(self, split, transform):
        with open(ROOT / f"splits/{split}.csv", newline="") as fh:
            self.rows = [(r["path"], int(r["label"])) for r in csv.DictReader(fh)]
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        path, label = self.rows[i]
        img = Image.open(ROOT / "data/png256" / path).convert("RGB")
        return self.transform(img), label


def sketch_stats():
    """Mean and standard deviation of the pixels, from every 10th training image."""
    rows = Sketches("train", None).rows[::10]
    pixels = np.stack([np.asarray(Image.open(ROOT / "data/png256" / path)) for path, _ in rows])
    return [float(pixels.mean() / 255)] * 3, [float(pixels.std() / 255)] * 3


def make_loaders(cfg, args):
    mean, std = sketch_stats() if args.norm == "sketch" else (cfg["mean"], cfg["std"])
    print("Normalisation:", args.norm, [round(v, 3) for v in (*mean, *std)])
    to_tensor = [T.ToTensor(), T.Normalize(mean, std)]
    train_tf = T.Compose([
        T.RandomHorizontalFlip(),
        T.RandomAffine(degrees=15, scale=(0.9, 1.1), fill=255,
                       interpolation=InterpolationMode.BILINEAR),
        T.RandomCrop(224),
        *to_tensor,
    ])
    eval_tf = T.Compose([T.CenterCrop(224), *to_tensor])
    data = {
        "train": Sketches("train", train_tf),
        "val": Sketches("val", eval_tf),
        "test": Sketches("test", eval_tf),
    }
    if args.smoke:
        data["train"] = Subset(data["train"], range(0, 12000, 12000 // args.smoke))
        data["val"] = Subset(data["val"], range(0, 4000, 10))
    common = dict(num_workers=args.workers, pin_memory=True)
    return {
        s: DataLoader(d, args.batch if s == "train" else 32, shuffle=(s == "train"),
                      drop_last=(s == "train"), **common)
        for s, d in data.items()
    }


@torch.no_grad()
def predict(model, loader, device, amp):
    model.eval()
    logits, labels = [], []
    for x, y in loader:
        with torch.autocast(device.type, torch.float16, enabled=amp):
            out = model(x.to(device, non_blocking=True))
        logits.append(out.float().cpu())
        labels.append(y)
    return torch.cat(logits), torch.cat(labels)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=16, help="images on the GPU at once")
    p.add_argument("--effective-batch", type=int, default=64, help="images per weight update")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--scratch", action="store_true", help="no pretrained weights")
    p.add_argument("--norm", choices=("imagenet", "sketch"), default="imagenet",
                   help="pixel normalisation; use sketch together with --scratch")
    p.add_argument("--amp", action="store_true", help="mixed precision (float16)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--smoke", type=int, default=0, help="speed/memory test on N images")
    args = p.parse_args()
    if args.effective_batch % args.batch:
        p.error("--effective-batch must be divisible by --batch")
    accum = args.effective_batch // args.batch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU")
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed)

    name = f"{args.model}{'_scratch' if args.scratch else ''}"
    name += f"{'_norm' if args.norm == 'sketch' else ''}_s{args.seed}"
    if args.lr != 1e-4:  # other learning rates get their own folder
        name += f"_lr{args.lr:.0e}"
    out = ROOT / "results" / name
    if (out / "logits.npz").exists() and not args.smoke:
        raise SystemExit(f"{name} is already finished.")

    model = timm.create_model(MODELS[args.model], pretrained=not args.scratch,
                              num_classes=250, drop_path_rate=0.1).to(device)
    loaders = make_loaders(timm.data.resolve_model_data_config(model), args)
    opt = torch.optim.AdamW(param_groups_weight_decay(model, 0.05), lr=args.lr)
    scaler = torch.amp.GradScaler(device.type, enabled=args.amp)

    epochs = 1 if args.smoke else args.epochs
    steps = len(loaders["train"]) // accum  # weight updates per epoch
    total, warmup = epochs * steps, min(3 * steps, epochs * steps // 5 + 1)

    def lr_at(step):  # linear warm-up, then cosine decay
        if step < warmup:
            return args.lr * (step + 1) / warmup
        return args.lr * 0.5 * (1 + math.cos(math.pi * (step - warmup) / (total - warmup)))

    start, best = 0, -1.0
    if not args.smoke:
        out.mkdir(parents=True, exist_ok=True)
        if (out / "last.pt").exists():  # continue an interrupted run
            ck = torch.load(out / "last.pt", map_location=device)
            if ck["args"] != vars(args):
                raise SystemExit(f"{name} was started with other settings: {ck['args']}")
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            scaler.load_state_dict(ck["scaler"])
            start, best = ck["epoch"] + 1, ck["best"]
            print(f"Resuming at epoch {start + 1}")
        else:
            params = sum(q.numel() for q in model.parameters())
            info = {**vars(args), "timm_name": MODELS[args.model], "params": params}
            (out / "config.json").write_text(json.dumps(info, indent=2))
            (out / "log.csv").write_text("epoch,train_loss,val_loss,val_acc,seconds\n")

    for epoch in range(start, epochs):
        torch.manual_seed(args.seed * 1000 + epoch)  # same data order after a resume
        model.train()
        t0, loss_sum, n_batches = time.time(), 0.0, steps * accum
        for i, (x, y) in enumerate(loaders["train"]):
            if i == n_batches:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, torch.float16, enabled=args.amp):
                loss = F.cross_entropy(model(x), y, label_smoothing=0.1)
            if not torch.isfinite(loss):
                raise SystemExit("Loss is NaN or infinite. If you used --amp, run without it.")
            scaler.scale(loss / accum).backward()
            loss_sum += loss.item()

            if (i + 1) % accum == 0:
                for g in opt.param_groups:
                    g["lr"] = lr_at(epoch * steps + i // accum)
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
            if args.smoke and i == 9:  # skip the slow first batches when timing
                t0, timed_from = time.time(), i + 1
        train_time = time.time() - t0

        t1 = time.time()
        logits, labels = predict(model, loaders["val"], device, args.amp)
        val_time = time.time() - t1
        val_loss = F.cross_entropy(logits, labels).item()
        val_acc = (logits.argmax(1) == labels).float().mean().item()

        if args.smoke:
            train_ips = (n_batches - timed_from) * args.batch / train_time
            minutes = (12000 / train_ips + 4000 / (len(labels) / val_time)) / 60
            print(f"Loss: {loss_sum / n_batches:.3f}")
            print(f"Training speed: {train_ips:.0f} images/s")
            if device.type == "cuda":
                print(f"Peak GPU memory: {torch.cuda.max_memory_reserved() / 1024**3:.2f} GB")
            print(f"Estimate: {minutes:.1f} min per epoch, "
                  f"{minutes * args.epochs / 60:.1f} h for {args.epochs} epochs")
            return

        seconds = train_time + val_time
        print(f"{name} epoch {epoch + 1}/{epochs}  train loss {loss_sum / n_batches:.3f}  "
              f"val loss {val_loss:.3f}  val acc {val_acc:.4f}  {seconds:.0f}s", flush=True)
        with open(out / "log.csv", "a") as fh:
            fh.write(f"{epoch + 1},{loss_sum / n_batches:.4f},{val_loss:.4f},{val_acc:.4f},{seconds:.0f}\n")
        if val_acc > best:
            best = val_acc
            torch.save(model.state_dict(), out / "best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best": best,
                    "args": vars(args)}, out / "last.pt")

    # Save the predictions of the best epoch. Test accuracy is not printed on purpose.
    model.load_state_dict(torch.load(out / "best.pt", map_location=device))
    arrays = {}
    for split in ("val", "test"):
        logits, labels = predict(model, loaders[split], device, args.amp)
        arrays[f"{split}_logits"], arrays[f"{split}_labels"] = logits.numpy(), labels.numpy()
    np.savez_compressed(out / "logits.npz", **arrays)
    (out / "last.pt").unlink()
    print(f"Finished {name}: best val acc {best:.4f}")


if __name__ == "__main__":
    main()