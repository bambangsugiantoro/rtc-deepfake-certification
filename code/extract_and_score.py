r"""Langkah 2 -- jalankan detektor pada semua gambar di manifest.csv.

Model:
  resnet50 / efficientnet_b0 : bobot hasil latih pada generator A (state_dict, indeks fake = 0).
                               Disimpan: p_fake + fitur penultimate (untuk weighted conformal).
  clip                       : CLIP ViT-L/14 (OpenAI) beku -> embedding 768-d ter-normalisasi.
                               p_fake dihitung nanti oleh train_probe.py (linear probe).

Keluaran per model per set: OUT\feats\<model>\<set>.npz  (path, y, p_fake, feat)
Bisa dilanjutkan (resume): set yang npz-nya sudah ada dilewati.

Pakai:
  python extract_and_score.py --out C:\deepfake\mtap_out --model resnet50 --weights C:\deepfake\output\model.pt
  python extract_and_score.py --out C:\deepfake\mtap_out --model efficientnet_b0 --weights C:\deepfake\output\model_effnet.pt
  python extract_and_score.py --out C:\deepfake\mtap_out --model clip
"""
import argparse, csv, os, time
import numpy as np, torch, torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

dev = "cuda" if torch.cuda.is_available() else "cpu"
TF_CNN = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


class Files(Dataset):
    def __init__(self, paths, tf): self.p, self.tf = paths, tf
    def __len__(self): return len(self.p)
    def __getitem__(self, i): return self.tf(Image.open(self.p[i]).convert("RGB"))


def load_cnn(arch, weights):
    if arch == "resnet50":
        m = models.resnet50(); m.fc = nn.Linear(m.fc.in_features, 2)
    else:
        m = models.efficientnet_b0(); m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 2)
    if weights:
        m.load_state_dict(torch.load(weights, map_location="cpu"))
    m.eval().to(dev); feats = {}
    m.avgpool.register_forward_hook(lambda mod, i, o: feats.__setitem__("f", torch.flatten(o, 1)))
    def run(x):
        with torch.no_grad():
            p = torch.softmax(m(x), 1)[:, 0]  # indeks 0 = fake (ImageFolder: fake, real)
        return p.float().cpu().numpy(), feats["f"].float().cpu().numpy()
    return run, TF_CNN


def load_clip(pretrained):
    import open_clip
    m, _, tf = open_clip.create_model_and_transforms("ViT-L-14", pretrained=pretrained)
    m.eval().to(dev)
    if dev == "cuda": m = m.half()
    def run(x):
        with torch.no_grad():
            f = m.encode_image(x.half() if dev == "cuda" else x)
            f = f / f.norm(dim=-1, keepdim=True)
        return np.full(len(x), np.nan, np.float32), f.float().cpu().numpy()
    return run, tf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True, choices=["resnet50", "efficientnet_b0", "clip"])
    ap.add_argument("--weights", default="")
    ap.add_argument("--clip_pretrained", default="openai", help="'openai' (default); kosongkan hanya untuk uji")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--sets", default="", help="daftar set dipisah koma (default: semua di manifest)")
    a = ap.parse_args()
    if a.model != "clip" and not a.weights:
        ap.error("--weights wajib untuk resnet50/efficientnet_b0")
    rows = list(csv.DictReader(open(os.path.join(a.out, "manifest.csv"), encoding="utf-8")))
    by_set = {}
    for r in rows:
        by_set.setdefault(r["set"], []).append(r)
    todo = [s.strip() for s in a.sets.split(",") if s.strip()] or list(by_set)
    run, tf = load_clip(a.clip_pretrained or None) if a.model == "clip" else load_cnn(a.model, a.weights)
    od = os.path.join(a.out, "feats", a.model); os.makedirs(od, exist_ok=True)
    print("device:", dev, "| model:", a.model, flush=True)
    T0 = time.time()
    for s in todo:
        fn = os.path.join(od, f"{s}.npz")
        if os.path.exists(fn):
            print(f"[{s}] sudah ada, dilewati"); continue
        rs = by_set[s]; paths = [r["path"] for r in rs]; y = np.array([int(r["y"]) for r in rs])
        dl = DataLoader(Files(paths, tf), batch_size=a.bs, shuffle=False, num_workers=0)
        P, F, t0 = [], [], time.time()
        for i, x in enumerate(dl, 1):
            p, f = run(x.to(dev)); P.append(p); F.append(f)
            if i % 20 == 0 or i == len(dl):
                done = min(i * a.bs, len(paths)); el = time.time() - t0
                print(f"[{s}] {done}/{len(paths)}  {el/60:.1f} min, ETA {el/done*(len(paths)-done)/60:.1f} min", flush=True)
        np.savez_compressed(fn, path=np.array(paths), y=y, p_fake=np.concatenate(P), feat=np.concatenate(F).astype(np.float16))
        print(f"[{s}] tersimpan -> {fn}", flush=True)
    print(f"selesai ({(time.time()-T0)/60:.1f} min)")


if __name__ == "__main__":
    main()
