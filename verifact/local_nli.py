"""
Local (trained) NLI backend for VeriFact. Drop-in alternative to the Groq zero-shot NLI.

    nli = LocalNLI("models/verifact-nli")
    nli.predict(premise, claim) -> {"verdict": "ENTAILED|CONTRADICTED|UNSUPPORTED", "reasoning": str, "probs": {...}}
"""
import os
from pathlib import Path
from typing import Dict, List, Optional

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Standardized canonical 3-way labels
LABELS = ["ENTAILED", "CONTRADICTED", "UNSUPPORTED"]


class LocalNLI:
    def __init__(self, model_dir: str = "models/verifact-nli", max_len: int = 512, device: Optional[str] = None):
        path = Path(model_dir)
        if path.exists():
            # Check for Git LFS text pointers instead of hydrated weights
            cfg_file = path / "config.json"
            if cfg_file.exists():
                try:
                    with open(cfg_file, "r", encoding="utf-8", errors="ignore") as f:
                        first_line = f.readline()
                        if first_line.startswith("version https://git-lfs"):
                            raise RuntimeError(
                                f"Model checkpoint at '{model_dir}' contains unpopulated Git LFS pointer files "
                                f"rather than binary weights. Run 'git lfs pull', host weights on Hugging Face Hub, "
                                f"or set NLI_BACKEND=groq to use zero-shot LLM inference."
                            )
                except UnicodeDecodeError:
                    pass
        elif not ("/" in model_dir and not model_dir.startswith((".", "/"))):
            # Not a local path and not a valid Hugging Face hub id (e.g., 'username/repo')
            raise FileNotFoundError(
                f"Trained NLI model not found at '{model_dir}'. Run: python train/train_nli.py, "
                f"or set NLI_BACKEND=groq."
            )

        if device:
            self.device = device
        elif torch.cuda.is_available():
            self.device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"

        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device).eval()
        self.max_len = max_len

        # Trust label mapping saved in checkpoint config, fallback to default
        if hasattr(self.model.config, "id2label") and self.model.config.id2label:
            self.id2label = {int(i): l for i, l in self.model.config.id2label.items()}
        else:
            self.id2label = {0: "ENTAILED", 1: "UNSUPPORTED", 2: "CONTRADICTED"}

    @staticmethod
    def is_available(model_dir: str = "models/verifact-nli") -> bool:
        """Checks if a valid, hydrated local checkpoint or Hugging Face Hub repo ID is configured."""
        p = Path(model_dir)
        if not p.exists():
            # Allow Hugging Face Hub repo IDs like 'zoRoo12/verifact-deberta-nli'
            return "/" in model_dir and not model_dir.startswith((".", "/", "models/"))
        cfg = p / "config.json"
        if not cfg.exists():
            return False
        try:
            with open(cfg, "r", encoding="utf-8", errors="ignore") as f:
                if f.readline().startswith("version https://git-lfs"):
                    return False
        except Exception:
            return False
        return True

    @torch.no_grad()
    def predict_batch(self, pairs: List[tuple]) -> List[Dict]:
        enc = self.tok([p for p, _ in pairs], [c for _, c in pairs], truncation=True,
                       max_length=self.max_len, padding=True, return_tensors="pt").to(self.device)
        probs = torch.softmax(self.model(**enc).logits, dim=-1).cpu()
        out = []
        for row in probs:
            idx = int(row.argmax())
            dist = {self.id2label[i]: round(float(row[i]), 4) for i in range(len(row))}
            out.append({
                "verdict": self.id2label[idx],
                "reasoning": f"Trained DeBERTa NLI: {self.id2label[idx]} "
                             f"(p={float(row[idx]):.2f}; " + ", ".join(f"{k}={v:.2f}" for k, v in dist.items()) + ")",
                "probs": dist,
            })
        return out

    def predict(self, premise: str, claim: str) -> Dict:
        return self.predict_batch([(premise, claim)])[0]
