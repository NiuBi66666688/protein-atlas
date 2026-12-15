"""Zero-shot scorers behind one interface."""
from __future__ import annotations

import numpy as np
import torch
from transformers import AutoTokenizer, EsmForMaskedLM

from .buckets import parse_mutant

AA = "ACDEFGHIKLMNPQRSTVWY"
MAX_TOKENS = 1024


class ESMMaskedMarginal:
    """Masked-marginal log-ratio. Multi-site mutants sum per-site log-ratios."""

    name = "esm"

    def __init__(self, model_dir: str, device: str = "cuda", batch: int = 8):
        self.device = device if torch.cuda.is_available() else "cpu"
        self.degraded = device == "cuda" and self.device == "cpu"
        self.batch = batch
        self.tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = EsmForMaskedLM.from_pretrained(model_dir, local_files_only=True)
        self.model.to(self.device).eval()
        self.cache: dict[str, dict[int, dict[str, float]]] = {}

    @torch.no_grad()
    def _need(self, seq: str, positions: list[int]):
        """Compute masked log-probs only for the positions we actually need."""
        cache = self.cache.setdefault(seq, {})
        todo = [p for p in positions if p not in cache]
        if not todo:
            return
        ids = self.tok(seq, return_tensors="pt")["input_ids"].to(self.device)[:, :MAX_TOKENS]
        length = ids.shape[1] - 2
        ids_aa = {a: self.tok.convert_tokens_to_ids(a) for a in AA}
        todo = [p for p in todo if 1 <= p <= length]
        for i in range(0, len(todo), self.batch):
            chunk = todo[i:i + self.batch]
            batch = ids.repeat(len(chunk), 1)
            for j, pos in enumerate(chunk):
                batch[j, pos] = self.tok.mask_token_id
            logits = self.model(batch).logits
            for j, pos in enumerate(chunk):
                lp = torch.log_softmax(logits[j, pos], dim=-1)
                cache[pos] = {a: float(lp[idx]) for a, idx in ids_aa.items()}

    def score(self, seq: str, mutants: list[str]) -> np.ndarray:
        parsed_all = [parse_mutant(m) for m in mutants]
        need = sorted({p for parsed in parsed_all if parsed for _, p, _ in parsed})
        if need:
            self._need(seq, need)
        cache = self.cache.get(seq, {})
        scores = np.full(len(mutants), np.nan)
        for i, parsed in enumerate(parsed_all):
            if not parsed:
                continue
            total = 0.0
            ok = True
            for wt, pos, mt in parsed:
                cell = cache.get(pos)
                if cell is None or pos > len(seq) or seq[pos - 1] != wt:
                    ok = False
                    break
                total += cell[mt] - cell[wt]
            if ok:
                scores[i] = total
        return scores
