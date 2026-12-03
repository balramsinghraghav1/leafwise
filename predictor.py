import os
import time

from knowledge import display


def _load_ckpt(torch, path):
    try:
        return torch.load(path, map_location="cpu")
    except Exception:  # newer torch is strict about what a file may contain; this is our own trusted file
        return torch.load(path, map_location="cpu", weights_only=False)


class Predictor:
    """Loads the trained checkpoint (model/plant_model.pt) once and classifies leaf images.
    Supports the DINOv2/DINOv3 + LoRA checkpoint (arch 'hf-vit') and the older GoogLeNet/AlexNet one."""

    def __init__(self, path: str):
        self.path, self.model, self.error, self.classes = path, None, None, []
        self.arch, self.gray, self.label = None, False, ""
        self.load()

    def load(self):
        if not os.path.exists(self.path):
            self.error = (f"Model file not found at '{self.path}'. "
                          "Copy your trained plant_model.pt into the model/ folder and restart the app.")
            return
        try:
            import torch
            from torchvision import transforms
            from model_def import MEAN, STD
            ckpt = _load_ckpt(torch, self.path)
            self.classes, self.gray = list(ckpt["classes"]), bool(ckpt.get("gray", False))
            if ckpt["arch"] == "hf-vit":
                try:
                    from transformers import AutoConfig, AutoModel
                except ImportError:
                    raise RuntimeError("the 'transformers' package is missing: run  pip install transformers")
                from model_def import HFNet
                cfg = type(AutoConfig.for_model(ckpt["model_type"])).from_dict(ckpt["config"])
                backbone = AutoModel.from_config(cfg)          # builds the shape only; no download needed
                backbone.load_state_dict({k: (v.float() if v.is_floating_point() else v)
                                          for k, v in ckpt["backbone"].items()})
                m = HFNet(backbone, cfg.hidden_size, len(self.classes), int(ckpt.get("n_reg", 0)))
                m.head.load_state_dict(ckpt["head"])
                hf = str(ckpt.get("hf_id", "hf-vit"))
                self.arch = hf
                self.label = ("DINOv3" if "dinov3" in hf.lower() else "DINOv2" if "dinov2" in hf.lower() else hf) + " + LoRA"
            else:
                from model_def import build_model
                m = build_model(ckpt["arch"], len(self.classes), pretrained=False)
                m.load_state_dict(ckpt["state_dict"])
                self.arch, self.label = ckpt["arch"], ckpt["arch"].capitalize()
            self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            m.eval().to(self.dev)
            self.tf = transforms.Compose([
                transforms.Resize((256, 256)), transforms.CenterCrop(224),
                transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
            self.torch, self.model = torch, m
        except Exception as e:  # keep the site alive and show the reason on the Detect page
            self.model, self.error = None, f"Could not load the model: {e}"

    def crops(self):
        keys = sorted({c.partition("___")[0] for c in self.classes})
        return sorted(({"value": k, "name": display(k + "___x")["crop"]} for k in keys), key=lambda c: c["name"])

    def predict(self, img, crop=None, k=5):
        torch = self.torch
        if self.gray:
            from PIL import ImageOps
            img = ImageOps.grayscale(img).convert("RGB")
        x = self.tf(img).unsqueeze(0).to(self.dev)
        t0 = time.perf_counter()
        with torch.no_grad():
            logits = self.model(x)[0].float().cpu()
        if crop:
            mask = torch.tensor([c.partition("___")[0] == crop for c in self.classes])
            if not bool(mask.any()):
                raise ValueError("That crop is not supported by the model.")
            logits = logits.masked_fill(~mask, float("-inf"))
            k = min(k, int(mask.sum()))
        probs = torch.softmax(logits, 0)
        vals, idx = torch.topk(probs, min(k, len(self.classes)))
        top = [{**display(self.classes[i]), "confidence": round(float(v), 4)}
               for v, i in zip(vals.tolist(), idx.tolist())]
        return {"top": top, "ms": round((time.perf_counter() - t0) * 1000)}
