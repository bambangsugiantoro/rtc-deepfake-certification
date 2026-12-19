r"""Feature/score extraction for the revision (all models, Linux manifest).
resnet50 / efficientnet_b0: score + penultimate features; clip: ViT-L/14 embedding (OpenAI weights);
dinov2: DINOv2 ViT-L/14 CLS embedding (facebook/dinov2-large). Output feats/<model>/<set>.npz, resumable."""
import argparse, csv, os, time
import numpy as np, torch, torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
dev = "cuda" if torch.cuda.is_available() else "cpu"
NORM = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
TF224 = transforms.Compose([transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC), transforms.ToTensor(), NORM])
TF_CNN = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), NORM])


class Files(Dataset):
    def __init__(self, p, tf): self.p, self.tf = p, tf
    def __len__(self): return len(self.p)
    def __getitem__(self, i): return self.tf(Image.open(self.p[i]).convert("RGB"))


def load(model, weights):
    if model in ("resnet50", "efficientnet_b0"):
        if model == "resnet50": m = models.resnet50(); m.fc = nn.Linear(m.fc.in_features, 2)
        else: m = models.efficientnet_b0(); m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 2)
        m.load_state_dict(torch.load(weights, map_location="cpu")); m.eval().to(dev); fe = {}
        m.avgpool.register_forward_hook(lambda mod, i, o: fe.__setitem__("f", torch.flatten(o, 1)))
        def run(x):
            with torch.no_grad(): p = torch.softmax(m(x), 1)[:, 0]
            return p.float().cpu().numpy(), fe["f"].float().cpu().numpy()
        return run, TF_CNN
    if model == "clip":
        import open_clip
        m, _, tf = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai"); m.eval().to(dev).half()
        def run(x):
            with torch.no_grad():
                f = m.encode_image(x.half()); f = f / f.norm(dim=-1, keepdim=True)
            return np.full(len(x), np.nan, np.float32), f.float().cpu().numpy()
        return run, tf
    from transformers import AutoModel
    m = AutoModel.from_pretrained("facebook/dinov2-large").eval().to(dev).half()
    def run(x):
        with torch.no_grad():
            f = m(pixel_values=x.half()).pooler_output; f = f / f.norm(dim=-1, keepdim=True)
        return np.full(len(x), np.nan, np.float32), f.float().cpu().numpy()
    return run, TF224


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True, choices=["resnet50", "efficientnet_b0", "clip", "dinov2"])
    ap.add_argument("--weights", default=""); ap.add_argument("--sets", required=True); ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(os.path.join(a.out, "manifest_linux.csv"), encoding="utf-8"))); by = {}
    for r in rows: by.setdefault(r["set"], []).append(r)
    run, tf = load(a.model, a.weights); od = os.path.join(a.out, "feats", a.model); os.makedirs(od, exist_ok=True)
    for s in [x for x in a.sets.split(",") if x]:
        fn = os.path.join(od, f"{s}.npz")
        if os.path.exists(fn): print(f"[{s}] exists"); continue
        rs = by[s]; paths = [r["path"] for r in rs]; y = np.array([int(r["y"]) for r in rs])
        dl = DataLoader(Files(paths, tf), batch_size=a.bs, shuffle=False, num_workers=a.workers)
        P, F, t0 = [], [], time.time()
        for x in dl:
            p, f = run(x.to(dev)); P.append(p); F.append(f)
        np.savez_compressed(fn, path=np.array(paths), y=y, p_fake=np.concatenate(P), feat=np.concatenate(F).astype(np.float16))
        print(f"[{s}] {len(paths)} images, {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
