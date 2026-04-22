"""IRIS-2 VLM.

Architecture (LLaVA-style):
  - Vision: nvidia/RADIO                     [FROZEN]
  - Language: ByteDance/Ouro-1.4B (LoopLM)   [FROZEN]
  - Connector: configurable-depth MLP projector [TRAINED]

The only trainable parameters are in ``MLPProjector``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


RADIO_HUB_REPO = "NVlabs/RADIO"
RADIO_VERSION = "radio_v2.5-h"
OURO_NAME = "ByteDance/Ouro-1.4B"


@dataclass
class IrisConfig:
    radio_version: str = RADIO_VERSION          # torch.hub version tag
    radio_repo: str = RADIO_HUB_REPO
    ouro_name: str = OURO_NAME
    image_size: int = 432                       # must be divisible by RADIO patch size (16)
    projector_hidden_mult: int = 1              # H = mult * llm_hidden
    projector_num_intermediate: int = 1         # H-wide layers before last Linear → llm_hidden
    torch_dtype: torch.dtype = torch.bfloat16
    compile_mode: str | None = None             # e.g. "default", "reduce-overhead", "max-autotune"
    compile_dynamic: bool = True                # allow dynamic seq lengths


class RadioImageTransform:
    """Preprocess PIL images for RADIO.

    RADIO ships its own ``input_conditioner`` that handles per-channel
    normalization internally, so we only resize + tensorize to ``[0, 1]``.
    """

    def __init__(self, image_size: int):
        self.image_size = image_size
        self._tx = T.Compose([
            T.Resize((image_size, image_size), interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),  # HWC uint8 -> CHW float in [0, 1]
        ])

    def __call__(self, images, return_tensors: str = "pt"):
        if isinstance(images, Image.Image):
            images = [images]
        tensors = [self._tx(img.convert("RGB")) for img in images]
        pixel_values = torch.stack(tensors, dim=0)
        if return_tensors == "pt":
            return {"pixel_values": pixel_values}
        return {"pixel_values": pixel_values.numpy()}


def _mlp_sequential(
    dims: Sequence[int], act: type[nn.Module] = nn.GELU
) -> nn.Sequential:
    """``Linear`` stack ``dims[0] → … → dims[-1]`` with ``act()`` after all but the last."""
    if len(dims) < 2:
        raise ValueError("mlp must have at least in_dim and out_dim")
    layers: list[nn.Module] = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            layers.append(act())
    return nn.Sequential(*layers)


class MLPProjector(nn.Module):
    """Nonlinear visual-token → LLM: ``num_intermediate + 1`` `Linear` layers, GELU between."""

    def __init__(
        self,
        vision_dim: int,
        llm_hidden: int,
        hidden_mult: int = 1,
        num_intermediate: int = 1,
    ):
        super().__init__()
        if num_intermediate < 1:
            raise ValueError("num_intermediate must be >= 1")
        h = llm_hidden * hidden_mult
        dims: list[int] = [vision_dim] + [h] * num_intermediate + [llm_hidden]
        self.net = _mlp_sequential(dims)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class IrisVLM(nn.Module):
    """Frozen RADIO + trainable MLP projector + frozen Ouro-1.4B."""

    def __init__(self, cfg: Optional[IrisConfig] = None):
        super().__init__()
        self.cfg = cfg or IrisConfig()

        # nvidia/RADIO via torch.hub (HF's remote code is incompatible with
        # transformers >= 4.55's per-parameter weight loading). Kept in fp32
        # because RADIO's input_conditioner has fp32-pinned buffers; we run
        # the forward under autocast instead of casting weights.
        self.vision = torch.hub.load(
            self.cfg.radio_repo,
            "radio_model",
            version=self.cfg.radio_version,
            progress=True,
            skip_validation=True,
        )
        self.image_processor = RadioImageTransform(self.cfg.image_size)

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.cfg.ouro_name, trust_remote_code=True
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # OuroConfig omits pad_token_id; inject from the tokenizer so the
        # model's __init__ can read config.pad_token_id.
        llm_config = AutoConfig.from_pretrained(self.cfg.ouro_name, trust_remote_code=True)
        if getattr(llm_config, "pad_token_id", None) is None:
            llm_config.pad_token_id = self.tokenizer.pad_token_id
        self.llm = AutoModelForCausalLM.from_pretrained(
            self.cfg.ouro_name,
            config=llm_config,
            trust_remote_code=True,
            torch_dtype=self.cfg.torch_dtype,
        )

        # Freeze both backbones; keep them in eval() so dropout etc. stays off.
        for p in self.vision.parameters():
            p.requires_grad_(False)
        for p in self.llm.parameters():
            p.requires_grad_(False)
        self.vision.eval()
        self.llm.eval()

        vision_dim = self._probe_vision_dim()
        llm_hidden = self.llm.config.hidden_size

        self.projector = MLPProjector(
            vision_dim=vision_dim,
            llm_hidden=llm_hidden,
            hidden_mult=self.cfg.projector_hidden_mult,
            num_intermediate=self.cfg.projector_num_intermediate,
        ).to(self.cfg.torch_dtype)

    def compile_components(self, mode: str = "default", dynamic: bool = True) -> "IrisVLM":
        """Wrap heavy submodules with torch.compile.

        Only the frozen vision + LM forwards matter for throughput; the
        projector is tiny so we skip it (also keeps its ``state_dict`` keys
        prefix-free for checkpoints). ``dynamic=True`` avoids recompiles when
        prompt / response lengths vary across batches; we also raise the
        dynamo cache limit to absorb the first few shape specializations.
        """
        import torch._dynamo as _dynamo

        _dynamo.config.cache_size_limit = max(_dynamo.config.cache_size_limit, 64)

        self.vision = torch.compile(self.vision, mode=mode, dynamic=dynamic, fullgraph=False)
        self.llm = torch.compile(self.llm, mode=mode, dynamic=dynamic, fullgraph=False)
        return self

    @staticmethod
    def _spatial_features(out) -> torch.Tensor:
        """Extract dense (B,T,D) features from a RADIO forward output."""
        for name in ("features", "spatial_features"):
            v = getattr(out, name, None)
            if v is not None:
                return v
        if isinstance(out, tuple) and len(out) >= 2:
            return out[1]
        raise TypeError(f"Cannot find spatial features on RADIO output: {type(out)}")

    def _vision_autocast(self):
        """Autocast context matching cfg.torch_dtype (bf16/fp16), or no-op for fp32."""
        dtype = self.cfg.torch_dtype
        if dtype in (torch.bfloat16, torch.float16):
            device = next(self.vision.parameters()).device
            return torch.autocast(device_type=device.type, dtype=dtype)

        import contextlib
        return contextlib.nullcontext()

    @torch.no_grad()
    def _probe_vision_dim(self) -> int:
        """Run RADIO once on a dummy image to discover spatial_features dim."""
        device = next(self.vision.parameters()).device
        dummy = torch.zeros(
            1, 3, self.cfg.image_size, self.cfg.image_size,
            device=device, dtype=torch.float32,
        )
        with self._vision_autocast():
            spatial = self._spatial_features(self.vision(dummy))
        assert spatial.dim() == 3, f"expected (B,T,D), got {tuple(spatial.shape)}"
        return spatial.shape[-1]

    def encode_images(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """(B,3,H,W) -> (B,T,llm_hidden) visual tokens in LLM embedding space.

        RADIO runs in fp32 weights under autocast so its mixed fp32 buffers
        (input_conditioner) stay consistent; output is cast to the projector
        dtype before the trainable MLP.
        """
        with torch.no_grad(), self._vision_autocast():
            spatial = self._spatial_features(self.vision(pixel_values.float()))
        return self.projector(
            spatial.to(self.projector.net[0].weight.dtype)
        )

    def _embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.llm.get_input_embeddings()(input_ids)

    def forward(
        self,
        pixel_values: torch.Tensor,          # (B, 3, H, W)
        prompt_ids: torch.Tensor,            # (B, Lp) right-padded
        prompt_mask: torch.Tensor,           # (B, Lp)
        response_ids: torch.Tensor,          # (B, Lr) right-padded
        response_mask: torch.Tensor,         # (B, Lr)
    ) -> torch.Tensor:
        """Vision-first forward: ``[visual, prompt, response]``.

        Ouro is a causal LM, so a token attends only to positions at or
        before it. Putting all visual tokens at the start guarantees that
        *every* text token (prompt and response) can attend to the image.
        CE loss is computed only over ``response`` positions; visual and
        prompt positions are masked to ``-100``.
        """
        B = pixel_values.size(0)
        device = pixel_values.device

        visual = self.encode_images(pixel_values)                 # (B, T, H)
        T = visual.size(1)

        prompt_emb = self._embed_tokens(prompt_ids)               # (B, Lp, H)
        resp_emb = self._embed_tokens(response_ids)               # (B, Lr, H)

        inputs_embeds = torch.cat([visual, prompt_emb, resp_emb], dim=1)  # (B, L, H)

        visual_mask = torch.ones(B, T, dtype=prompt_mask.dtype, device=device)
        attention_mask = torch.cat([visual_mask, prompt_mask, response_mask], dim=1)

        ignore = torch.full(
            (B, T + prompt_ids.size(1)), -100, dtype=torch.long, device=device
        )
        resp_labels = response_ids.masked_fill(response_mask == 0, -100)
        labels = torch.cat([ignore, resp_labels], dim=1)

        return self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
            use_cache=False,
        )

    def trainable_parameters(self):
        return [p for p in self.projector.parameters() if p.requires_grad]
