"""Datasets for IRIS-2 projector training.

Two sources are supported:

1. ``ImageCaptionJSONL`` — simple custom JSONL:
       {"image": "path.jpg", "prompt": "Describe the image.", "response": "A cat."}

2. ``LLaVAPretrainDataset`` — the canonical Stage-1 alignment corpus
   ``liuhaotian/LLaVA-Pretrain`` (``blip_laion_cc_sbu_558k.json``). Each item
   has a two-turn ``conversations`` list of the form::

       [{"from": "human", "value": "<image>\\nDescribe ..."},
        {"from": "gpt",   "value": "A black and white cat on a red sofa."}]

   We strip the ``<image>`` marker from the prompt because visual tokens are
   prepended by the model, not inlined into the prompt text.

CE loss is computed only over ``response`` tokens; prompt + visual token
positions are masked to ``-100`` inside ``IrisVLM.forward``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import Dataset


_IMAGE_PLACEHOLDER_RE = re.compile(r"<image>\s*", flags=re.IGNORECASE)


@dataclass
class Sample:
    image_path: str
    prompt: str
    response: str


class ImageCaptionJSONL(Dataset):
    def __init__(self, jsonl_path: str, image_root: str | None = None):
        self.items: list[Sample] = []
        root = Path(image_root) if image_root else None
        with open(jsonl_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                img = obj["image"]
                if root is not None and not Path(img).is_absolute():
                    img = str(root / img)
                self.items.append(
                    Sample(
                        image_path=img,
                        prompt=obj.get("prompt", ""),
                        response=obj["response"],
                    )
                )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Sample:
        return self.items[idx]


class LLaVAPretrainDataset(Dataset):
    """LLaVA-Pretrain BLIP-558K loader for projector alignment.

    Args:
        annotations_file: path to ``blip_laion_cc_sbu_558k.json``.
        image_root:       directory that contains the LLaVA-Pretrain ``images/``
                          tree (where the per-sample ``image`` field is a
                          relative path like ``00453/004539375.jpg``).
        skip_missing:     silently drop items whose image file does not exist
                          on disk (handy if you only extracted a subset).
    """

    def __init__(
        self,
        annotations_file: str,
        image_root: str,
        skip_missing: bool = True,
        check_image_files: bool = False,
    ):
        # ``check_image_files=True`` calls ``Path.exists`` once per sample (~558K
        # syscalls) — very slow on large trees / network disks and looks "stuck"
        # after the model loads. For a *full* LLaVA-Pretrain image extract,
        # leave this **False** and trust the JSON (missing files will fail at
        # ``Image.open`` in the collate step instead).
        print(
            f"[LLaVAPretrainDataset] reading {annotations_file!r} ...",
            flush=True,
        )
        with open(annotations_file, "r") as f:
            raw = json.load(f)
        print(f"[LLaVAPretrainDataset] JSON loaded: {len(raw):,} records", flush=True)

        root = Path(image_root)
        self.items: list[Sample] = []
        kept = dropped = 0
        for i, obj in enumerate(raw):
            if i > 0 and i % 100_000 == 0:
                print(f"[LLaVAPretrainDataset] indexed {i:,} / {len(raw):,} ...", flush=True)
            rel = obj.get("image")
            if rel is None:
                dropped += 1
                continue
            img_path = root / rel
            if check_image_files and skip_missing and not img_path.exists():
                dropped += 1
                continue

            prompt, response = self._parse_conversations(obj.get("conversations", []))
            if response is None:
                dropped += 1
                continue

            self.items.append(
                Sample(image_path=str(img_path), prompt=prompt, response=response)
            )
            kept += 1

        if kept == 0:
            raise RuntimeError(
                f"LLaVAPretrainDataset: 0 usable samples under {image_root}. "
                f"Are the images extracted there? ({dropped} dropped)"
            )
        print(f"[LLaVAPretrainDataset] kept={kept:,}  dropped={dropped:,}", flush=True)

    @staticmethod
    def _parse_conversations(turns: list[dict]) -> tuple[str, str | None]:
        """Return (prompt, response). ``<image>`` markers are stripped."""
        prompt, response = "", None
        for t in turns:
            who = t.get("from")
            text = t.get("value", "")
            text = _IMAGE_PLACEHOLDER_RE.sub("", text).strip()
            if who == "human" and not prompt:
                prompt = text
            elif who == "gpt" and response is None:
                response = text
        return prompt, response

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Sample:
        return self.items[idx]


class IrisCollator:
    """Produces the tensors expected by ``IrisVLM.forward``.

    - Runs the RADIO image processor on PIL images.
    - Tokenizes ``prompt`` and ``response`` separately so the trainer can mask
      CE loss on prompt/visual positions.
    """

    def __init__(
        self,
        tokenizer,
        image_processor,
        max_prompt_len: int = 64,
        max_response_len: int = 192,
        add_bos_to_prompt: bool = True,
        add_eos_to_response: bool = True,
    ):
        self.tok = tokenizer
        self.img_proc = image_processor
        self.max_prompt_len = max_prompt_len
        self.max_response_len = max_response_len
        self.add_bos_to_prompt = add_bos_to_prompt
        self.add_eos_to_response = add_eos_to_response

    def _encode_side(
        self, texts: list[str], max_len: int, add_bos: bool, add_eos: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pad_id = self.tok.pad_token_id
        bos_id = self.tok.bos_token_id
        eos_id = self.tok.eos_token_id

        id_lists: list[list[int]] = []
        for t in texts:
            ids = self.tok(t, add_special_tokens=False)["input_ids"]
            if add_bos and bos_id is not None:
                ids = [bos_id] + ids
            if add_eos and eos_id is not None:
                ids = ids + [eos_id]
            ids = ids[:max_len]
            id_lists.append(ids)

        L = max((len(x) for x in id_lists), default=1)
        L = max(L, 1)
        input_ids = torch.full((len(texts), L), pad_id, dtype=torch.long)
        attn = torch.zeros((len(texts), L), dtype=torch.long)
        for i, ids in enumerate(id_lists):
            input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            attn[i, : len(ids)] = 1
        return input_ids, attn

    def __call__(self, batch: list[Sample]) -> dict[str, Any]:
        images = [Image.open(s.image_path).convert("RGB") for s in batch]
        pixel_values = self.img_proc(images=images, return_tensors="pt")["pixel_values"]

        prompt_ids, prompt_mask = self._encode_side(
            [s.prompt for s in batch],
            self.max_prompt_len,
            add_bos=self.add_bos_to_prompt,
            add_eos=False,
        )
        response_ids, response_mask = self._encode_side(
            [s.response for s in batch],
            self.max_response_len,
            add_bos=False,
            add_eos=self.add_eos_to_response,
        )

        return {
            "pixel_values": pixel_values,
            "prompt_ids": prompt_ids,
            "prompt_mask": prompt_mask,
            "response_ids": response_ids,
            "response_mask": response_mask,
        }
