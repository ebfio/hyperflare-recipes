# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Self-contained GLM-5.4 (GlmLoop) vision tower with unclamped SwiGLU and rms_norm_eps=1e-5.

Zero ``transformers`` dependency: implements ``GlmLoopVisionModel`` directly to match
``RadixArk/GLM-5.4-NVFP4`` (``model_type: "glm_loop_vision"``) and ``Deep-Spark/vllm-iluvatar``
``glm_loop/multimodal.py``:
  * NO SwiGLU clamping (unlike GLM-5.3 / ``Glm5NextVisionModel`` which clamps at ``+/-10.0``);
  * ``rms_norm_eps = 1e-5`` everywhere (``norm1``, ``norm2``, ``q_norm``, ``k_norm``,
    ``post_layernorm``, and ``merger.post_projection_norm`` — NO ``1e-6`` override!);
  * ``out_hidden_size = 6144``, ``projection_intermediate_size = 10240``,
    ``downsample.weight`` reshaped via ``permute(0, 2, 3, 1).reshape(6144, 4096)``;
  * Axial 2D vision RoPE (``rope_theta = 10000.0``, ``head_dim = 64``, ``spatial_dim = 32``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from hyperflare_recipes.components.linear import UnquantizedProjection, prepare_projection
from hyperflare_recipes.components.varlen_attention import PreparedVarlenAttention
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

GLM54_VISION_EXPECTED = {
    "hidden_size": 1024,
    "num_heads": 16,
    "intermediate_size": 4096,
    "depth": 24,
    "out_hidden_size": 6144,
    "projection_intermediate_size": 10240,
    "patch_size": 14,
    "temporal_patch_size": 2,
    "spatial_merge_size": 2,
    "in_channels": 3,
}


@dataclass(frozen=True)
class GlmLoopVisionConfig:
    """Validated GLM-5.4 vision tower configuration (unclamped SwiGLU, ``rms_norm_eps=1e-5``)."""

    hidden_size: int = 1024
    num_heads: int = 16
    intermediate_size: int = 4096
    depth: int = 24
    out_hidden_size: int = 6144
    projection_intermediate_size: int = 10240
    patch_size: int = 14
    temporal_patch_size: int = 2
    spatial_merge_size: int = 2
    in_channels: int = 3
    rms_norm_eps: float = 1e-5
    attention_bias: bool = True
    attention_dropout: float = 0.0
    hidden_act: str = "silu"
    rope_theta: float = 10000.0
    model_type: str = "glm_loop_vision"

    @classmethod
    def from_dict(cls, data: Mapping[str, object] | GlmLoopVisionConfig) -> GlmLoopVisionConfig:
        if isinstance(data, cls):
            return data
        if not isinstance(data, Mapping):
            raise TypeError(f"GlmLoopVisionConfig expects a mapping, got {type(data)!r}")
        rope_params = data.get("rope_parameters")
        rope_theta = 10000.0
        if isinstance(rope_params, Mapping) and "rope_theta" in rope_params:
            rope_theta = float(rope_params["rope_theta"])
        elif "rope_theta" in data:
            rope_theta = float(data["rope_theta"])
        cfg = cls(
            hidden_size=int(data.get("hidden_size", 1024)),
            num_heads=int(data.get("num_heads", 16)),
            intermediate_size=int(data.get("intermediate_size", 4096)),
            depth=int(data.get("depth", 24)),
            out_hidden_size=int(data.get("out_hidden_size", 6144)),
            projection_intermediate_size=int(data.get("projection_intermediate_size", 10240)),
            patch_size=int(data.get("patch_size", 14)),
            temporal_patch_size=int(data.get("temporal_patch_size", 2)),
            spatial_merge_size=int(data.get("spatial_merge_size", 2)),
            in_channels=int(data.get("in_channels", 3)),
            rms_norm_eps=float(data.get("rms_norm_eps", 1e-5)),
            attention_bias=bool(data.get("attention_bias", True)),
            attention_dropout=float(data.get("attention_dropout", 0.0)),
            hidden_act=str(data.get("hidden_act", "silu")),
            rope_theta=rope_theta,
            model_type=str(data.get("model_type", "glm_loop_vision")),
        )
        if cfg.hidden_act != "silu":
            raise ValueError(f"GlmLoopVisionConfig requires hidden_act=silu, got {cfg.hidden_act!r}")
        if not cfg.attention_bias:
            raise ValueError("GlmLoopVisionConfig requires attention_bias=True")
        if cfg.model_type not in ("glm_loop_vision", "glm5_next_vision"):
            raise ValueError(f"unsupported GlmLoop vision model_type {cfg.model_type!r}")
        if cfg.rms_norm_eps <= 0:
            raise ValueError(f"GlmLoopVisionConfig requires positive rms_norm_eps, got {cfg.rms_norm_eps!r}")
        return cfg


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate the second half of the last dimension with negated sign."""
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rotary_pos_emb_vision(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply axial 2D vision RoPE in FP32 and return tensors in their original dtypes."""
    orig_q_dtype = q.dtype
    orig_k_dtype = k.dtype
    qf, kf = q.float(), k.float()
    cos_f, sin_f = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
    q_embed = (qf * cos_f) + (rotate_half(qf) * sin_f)
    k_embed = (kf * cos_f) + (rotate_half(kf) * sin_f)
    return q_embed.to(orig_q_dtype), k_embed.to(orig_k_dtype)


class GlmLoopRMSNorm(nn.Module):
    """Exact RMSNorm keeping ``variance_epsilon = 1e-5`` across all GLM-5.4 vision norms."""

    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = float(eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        xf = hidden_states.to(torch.float32)
        variance = xf.pow(2).mean(-1, keepdim=True)
        normed = xf * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * normed.to(input_dtype)


class GlmLoopVisionRotaryEmbedding(nn.Module):
    """Axial 2D vision rotary embedding (``rope_theta=10000``, ``head_dim=64``, ``spatial_dim=32``)."""

    def __init__(self, config: GlmLoopVisionConfig) -> None:
        super().__init__()
        dim = config.hidden_size // config.num_heads
        spatial_dim = dim // 2
        inv_freq = 1.0 / (
            float(config.rope_theta) ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32) / float(spatial_dim))
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # position_ids: [patches, 2] where col 0 = h coord, col 1 = w coord.
        freqs = position_ids[..., None].float() * self.inv_freq.to(device=x.device, dtype=torch.float32)
        cos = self._recompose(freqs.cos())
        sin = self._recompose(freqs.sin())
        return cos, sin

    @staticmethod
    def _recompose(freq: torch.Tensor) -> torch.Tensor:
        freq_hw = torch.cat((freq[:, 0], freq[:, 1]), dim=-1)
        return torch.cat((freq_hw, freq_hw), dim=-1)


class GlmLoopVisionPatchEmbed(nn.Module):
    """3D spatio-temporal patch convolution ``[1024, 3, 2, 14, 14]`` + bias ``[1024]``."""

    def __init__(self, config: GlmLoopVisionConfig) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.temporal_patch_size = config.temporal_patch_size
        self.in_channels = config.in_channels
        self.embed_dim = config.hidden_size
        kernel = (self.temporal_patch_size, self.patch_size, self.patch_size)
        self.proj = nn.Conv3d(self.in_channels, self.embed_dim, kernel_size=kernel, stride=kernel, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        target_dtype = self.proj.weight.dtype
        patches = hidden_states.view(
            -1, self.in_channels, self.temporal_patch_size, self.patch_size, self.patch_size
        )
        return self.proj(patches.to(dtype=target_dtype)).view(-1, self.embed_dim)


class GlmLoopVisionMLP(nn.Module):
    """Unclamped SwiGLU MLP for GLM-5.4 vision blocks (NO ``swiglu_limit`` clamp)."""

    def __init__(self, config: GlmLoopVisionConfig, bias: bool = True) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=bias)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=bias)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states))


class GlmLoopPatchMerger(nn.Module):
    """Unclamped SwiGLU patch merger projecting 6144 -> 10240 -> 6144 with ``LayerNorm(6144, eps=1e-5)``."""

    def __init__(
        self,
        dim: int = 6144,
        context_dim: int = 10240,
        eps: float = 1e-5,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=bias)
        self.post_projection_norm = nn.LayerNorm(dim, eps=float(eps))
        self.gate_proj = nn.Linear(dim, context_dim, bias=bias)
        self.up_proj = nn.Linear(dim, context_dim, bias=bias)
        self.down_proj = nn.Linear(context_dim, dim, bias=bias)
        self.act1 = nn.GELU()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.act1(self.post_projection_norm(self.proj(hidden_states)))
        return self.down_proj(F.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states))


class GlmLoopVisionAttention(nn.Module):
    """Reference eager variable-length vision attention with Q/K RMSNorm(eps=1e-5) and 2D RoPE."""

    def __init__(self, config: GlmLoopVisionConfig) -> None:
        super().__init__()
        self.dim = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = self.dim // self.num_heads
        self.scaling = self.head_dim ** -0.5
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=config.attention_bias)
        self.proj = nn.Linear(self.dim, self.dim, bias=config.attention_bias)
        self.q_norm = GlmLoopRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = GlmLoopRMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        seq_len = hidden_states.shape[0]
        projected = self.qkv(hidden_states).view(seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = projected[:, 0], projected[:, 1], projected[:, 2]
        q, k = apply_rotary_pos_emb_vision(self.q_norm(q), self.k_norm(k), *position_embeddings)

        lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
        out = torch.zeros_like(v)
        offset = 0
        for length in lengths:
            n = int(length)
            if n <= 0:
                continue
            q_seg = q[offset : offset + n].transpose(0, 1).unsqueeze(0)
            k_seg = k[offset : offset + n].transpose(0, 1).unsqueeze(0)
            v_seg = v[offset : offset + n].transpose(0, 1).unsqueeze(0)
            attn = F.scaled_dot_product_attention(q_seg, k_seg, v_seg, is_causal=False, scale=self.scaling)
            out[offset : offset + n] = attn.squeeze(0).transpose(0, 1)
            offset += n
        return self.proj(out.reshape(seq_len, self.dim))


class GlmLoopVisionBlock(nn.Module):
    """GLM-5.4 vision encoder block keeping ``rms_norm_eps=1e-5`` everywhere and unclamped SwiGLU."""

    def __init__(self, config: GlmLoopVisionConfig) -> None:
        super().__init__()
        self.norm1 = GlmLoopRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.norm2 = GlmLoopRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attn = GlmLoopVisionAttention(config)
        self.mlp = GlmLoopVisionMLP(config, bias=config.attention_bias)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states),
            cu_seqlens=cu_seqlens,
            position_embeddings=position_embeddings,
        )
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states


class GlmLoopVisionModel(nn.Module):
    """Complete self-contained 24-block GLM-5.4 vision encoder (347 BF16 checkpoint parameters)."""

    def __init__(self, config: GlmLoopVisionConfig | Mapping[str, object]) -> None:
        super().__init__()
        cfg = GlmLoopVisionConfig.from_dict(config)
        self.config = cfg
        self.spatial_merge_size = cfg.spatial_merge_size
        self.patch_size = cfg.patch_size
        self.patch_embed = GlmLoopVisionPatchEmbed(cfg)
        self.rotary_pos_emb = GlmLoopVisionRotaryEmbedding(cfg)
        self.blocks = nn.ModuleList([GlmLoopVisionBlock(cfg) for _ in range(cfg.depth)])
        self.post_layernorm = GlmLoopRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.downsample = nn.Conv2d(
            in_channels=cfg.hidden_size,
            out_channels=cfg.out_hidden_size,
            kernel_size=cfg.spatial_merge_size,
            stride=cfg.spatial_merge_size,
            bias=True,
        )
        self.merger = GlmLoopPatchMerger(
            dim=cfg.out_hidden_size,
            context_dim=cfg.projection_intermediate_size,
            eps=cfg.rms_norm_eps,
            bias=False,
        )

    def forward(
        self,
        pixel_values: torch.Tensor,
        position_ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> torch.Tensor:
        hidden = self.patch_embed(pixel_values)
        rope = self.rotary_pos_emb(hidden, position_ids)
        for block in self.blocks:
            hidden = block(hidden, cu_seqlens=cu_seqlens, position_embeddings=rope)
        hidden = self.post_layernorm(hidden)
        m = self.spatial_merge_size
        hidden = hidden.view(-1, m, m, hidden.shape[-1]).permute(0, 3, 1, 2)
        hidden = self.downsample(hidden).view(-1, self.config.out_hidden_size)
        return self.merger(hidden)


@dataclass(frozen=True)
class VisionMetadata:
    position_ids: torch.Tensor
    cu_seqlens: torch.Tensor
    num_patches: torch.Tensor

    @classmethod
    def allocate(cls, patches: int, images: int, device: torch.device | str) -> VisionMetadata:
        if patches <= 0 or patches % 4 or images <= 0:
            raise ValueError("GLM-5.4 vision requires positive image capacity and patch capacity divisible by four")
        return cls(
            torch.zeros((patches, 2), dtype=torch.int64, device=device),
            torch.zeros(images + 1, dtype=torch.int32, device=device),
            torch.zeros(1, dtype=torch.int32, device=device),
        )


@dataclass(frozen=True)
class VisionScratch:
    patches: torch.Tensor
    hidden: torch.Tensor
    qkv: torch.Tensor
    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    attention: torch.Tensor
    projected: torch.Tensor
    gate: torch.Tensor
    up: torch.Tensor
    merged: torch.Tensor
    merger_gate: torch.Tensor
    merger_up: torch.Tensor
    output: torch.Tensor

    @classmethod
    def allocate(cls, patches: int, device: torch.device | str) -> VisionScratch:
        if patches <= 0 or patches % 4:
            raise ValueError("GLM-5.4 vision patch capacity must be positive and divisible by four")

        def zeros(*shape: int) -> torch.Tensor:
            return torch.zeros(shape, dtype=torch.bfloat16, device=device)

        return cls(
            zeros(patches, 1176),
            zeros(patches, 1024),
            zeros(patches, 3072),
            zeros(patches, 16, 64),
            zeros(patches, 16, 64),
            zeros(patches, 16, 64),
            zeros(patches, 1024),
            zeros(patches, 1024),
            zeros(patches, 4096),
            zeros(patches, 4096),
            zeros(patches // 4, 6144),
            zeros(patches // 4, 10240),
            zeros(patches // 4, 10240),
            zeros(patches // 4, 6144),
        )

    def rows(self, patches: int) -> VisionScratch:
        if patches <= 0 or patches % 4 or patches > self.patches.shape[0]:
            raise ValueError("GLM-5.4 vision view exceeds its patch capacity")
        merged = {"merged", "merger_gate", "merger_up", "output"}
        return type(self)(
            *(
                getattr(self, name)[: patches // 4 if name in merged else patches]
                for name in self.__dataclass_fields__
            )
        )


@weight_container(("parameters", "projections", "downsample"))
@dataclass(frozen=True)
class VisionWeights:
    parameters: dict[str, torch.Tensor]
    projections: dict[str, object]
    downsample: torch.Tensor

    @classmethod
    def load(cls, module: GlmLoopVisionModel, loader) -> VisionWeights:
        parameters: dict[str, torch.Tensor] = {}
        projections: dict[str, object] = {}
        for path, _ in module.named_parameters():
            prefix = "model.visual." + path.removesuffix(".weight")
            parent, _, attribute = path.rpartition(".")
            if attribute == "weight" and isinstance(module.get_submodule(parent), nn.Linear):
                projections[path.removesuffix(".weight")] = loader.load_linear(prefix)
            else:
                parameters[path] = loader.load_tensor("model.visual." + path)
        # Patch rows are ordered [merge_h, merge_w, channel]. Conv2d stores
        # weights as [out=6144, channel=1024, merge_h=2, merge_w=2]; transpose once at load.
        downsample = persistent_copy(
            parameters["downsample.weight"].permute(0, 2, 3, 1).reshape(6144, 4096).contiguous()
        )
        record_numeric_tensor(downsample)
        return cls(parameters, projections, downsample)

    @classmethod
    def from_state_dict(
        cls,
        module: GlmLoopVisionModel,
        state_dict: Mapping[str, torch.Tensor],
        *,
        prefix: str = "model.visual.",
        device: torch.device | str | None = None,
    ) -> VisionWeights:
        """Build ``VisionWeights`` from an in-memory state dict (useful for parity tests)."""
        parameters: dict[str, torch.Tensor] = {}
        projections: dict[str, object] = {}
        for path, _ in module.named_parameters():
            key = prefix + path
            tensor = state_dict[key]
            if device is not None:
                tensor = tensor.to(device=device)
            tensor = tensor.contiguous()
            parent, _, attribute = path.rpartition(".")
            if attribute == "weight" and isinstance(module.get_submodule(parent), nn.Linear):
                projections[path.removesuffix(".weight")] = tensor
            else:
                parameters[path] = tensor
        downsample = parameters["downsample.weight"].permute(0, 2, 3, 1).reshape(6144, 4096).contiguous()
        return cls(parameters, projections, downsample)


class _Linear(nn.Module):
    def __init__(self, projection, bias: torch.Tensor | None = None) -> None:
        super().__init__()
        self.projection = projection
        self.bias = bias

    def forward(self, source: torch.Tensor) -> torch.Tensor:
        result = self.projection(source)
        if self.bias is not None:
            result.add_(self.bias)
        return result


class _Attention(nn.Module):
    def __init__(
        self,
        module: GlmLoopVisionAttention,
        scratch: VisionScratch,
        metadata: VisionMetadata,
        weights: Mapping[str, object],
        *,
        session,
        name: str,
        shared: _Attention | None = None,
        projection_workspace=None,
        attention_workspace=None,
        compute_sms: int | None = None,
    ) -> None:
        super().__init__()
        self.scratch = scratch
        self.q_norm, self.k_norm = module.q_norm, module.k_norm
        proj_kw = {"compute_sms": compute_sms} if compute_sms is not None else {}
        self.qkv = prepare_projection(
            scratch.hidden,
            weights["qkv"],
            scratch.qkv,
            session=session,
            name=f"{name}.qkv",
            bias=module.qkv.bias,
            workspace=projection_workspace,
            activation_mode="quantized",
            **proj_kw,
        )
        self.proj = prepare_projection(
            scratch.attention,
            weights["proj"],
            scratch.projected,
            session=session,
            name=f"{name}.proj",
            bias=module.proj.bias,
            workspace=projection_workspace,
            activation_mode="quantized",
            **proj_kw,
        )
        self.attention = (
            shared.attention
            if shared is not None
            else PreparedVarlenAttention(
                scratch.query,
                scratch.key,
                scratch.value,
                metadata.cu_seqlens,
                scratch.attention.view_as(scratch.query),
                session=session,
                workspace=attention_workspace,
                name=name,
            )
        )
        self.owns_attention = shared is None

    def functional(self, *, session) -> _Attention:
        self.qkv.functional(session=session)
        self.proj.functional(session=session)
        if self.owns_attention:
            self.attention.functional(session=session)
        self.scratch = None
        return self

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        projected = self.qkv(hidden_states).view(-1, 3, 16, 64)
        query, key = apply_rotary_pos_emb_vision(
            self.q_norm(projected[:, 0]),
            self.k_norm(projected[:, 1]),
            *position_embeddings,
        )
        attended = self.attention(
            query.contiguous(),
            key.contiguous(),
            projected[:, 2].contiguous(),
            cu_seqlens,
        )
        return self.proj(attended.view(hidden_states.shape[0], 1024))


class PreparedVision:
    """Encode packed GLM-5.4 patches with a fixed capacity and device-resident lengths.

    Retains exact GLM-5.4 semantics: ``rms_norm_eps=1e-5`` on every norm, axial 2D RoPE,
    **unclamped** SwiGLU in both blocks and patch merger, and ``out_hidden_size=6144``.
    """

    def __init__(
        self,
        module: GlmLoopVisionModel,
        scratch: VisionScratch,
        metadata: VisionMetadata,
        weights: VisionWeights,
        *,
        session,
        name: str = "vision",
        projection_workspace=None,
        attention_workspace=None,
        compute_sms: int | None = None,
    ) -> None:
        config = module.config
        if any(getattr(config, key) != value for key, value in GLM54_VISION_EXPECTED.items()):
            raise ValueError("GLM-5.4 vision geometry differs from the checkpoint contract")
        capacity, device = scratch.hidden.shape[0], scratch.hidden.device
        if metadata.position_ids.shape != (capacity, 2):
            raise ValueError("GLM-5.4 vision metadata and scratch capacities differ")
        if metadata.num_patches.item() or bool(metadata.cu_seqlens.any().item()):
            raise ValueError("GLM-5.4 vision preparation requires inactive metadata")
        # GLM-5.4 keeps rms_norm_eps = 1e-5 on EVERY vision norm (NO 1e-6 override!).
        expected_eps = float(config.rms_norm_eps)
        for norm in (
            module.post_layernorm,
            *(
                n
                for block in module.blocks
                for n in (block.norm1, block.norm2, block.attn.q_norm, block.attn.k_norm)
            ),
        ):
            norm.variance_epsilon = expected_eps
        self.module, self.scratch, self.metadata = module, scratch, metadata
        for path, tensor in weights.parameters.items():
            parent, _, attribute = path.rpartition(".")
            setattr(module.get_submodule(parent), attribute, nn.Parameter(tensor, requires_grad=False))
        proj_kw = {"compute_sms": compute_sms} if compute_sms is not None else {}
        self.patch_embed = _Linear(
            UnquantizedProjection(
                scratch.patches,
                module.patch_embed.proj.weight.flatten(1),
                scratch.hidden,
                session=session,
                name=f"{name}.patch_embed",
                **proj_kw,
            ),
            module.patch_embed.proj.bias,
        )
        module.rotary_pos_emb = GlmLoopVisionRotaryEmbedding(config).to(device)
        for index, block in enumerate(module.blocks):
            prefix = f"blocks.{index}"
            block.attn = _Attention(
                block.attn,
                scratch,
                metadata,
                {key: weights.projections[f"{prefix}.attn.{key}"] for key in ("qkv", "proj")},
                session=session,
                name=f"{name}.{prefix}.attn",
                shared=module.blocks[0].attn if index else None,
                projection_workspace=projection_workspace,
                attention_workspace=attention_workspace,
                **proj_kw,
            )
            for key, source, output in (
                ("gate_proj", scratch.hidden, scratch.gate),
                ("up_proj", scratch.hidden, scratch.up),
                ("down_proj", scratch.gate, scratch.projected),
            ):
                original = getattr(block.mlp, key)
                setattr(
                    block.mlp,
                    key,
                    _Linear(
                        prepare_projection(
                            source,
                            weights.projections[f"{prefix}.mlp.{key}"],
                            output,
                            session=session,
                            name=f"{name}.{prefix}.mlp.{key}",
                            activation_mode="auto",
                            bias=original.bias,
                            workspace=projection_workspace,
                            **proj_kw,
                        )
                    ),
                )
        self.downsample = _Linear(
            UnquantizedProjection(
                scratch.hidden.view(-1, 4096),
                weights.downsample,
                scratch.merged,
                session=session,
                name=f"{name}.downsample",
                **proj_kw,
            ),
            module.downsample.bias,
        )
        for key, source, output in (
            ("proj", scratch.merged, scratch.output),
            ("gate_proj", scratch.output, scratch.merger_gate),
            ("up_proj", scratch.output, scratch.merger_up),
            ("down_proj", scratch.merger_gate, scratch.output),
        ):
            original = getattr(module.merger, key)
            setattr(
                module.merger,
                key,
                _Linear(
                    prepare_projection(
                        source,
                        weights.projections[f"merger.{key}"],
                        output,
                        session=session,
                        name=f"{name}.merger.{key}",
                        activation_mode="auto",
                        bias=original.bias,
                        workspace=projection_workspace,
                        **proj_kw,
                    )
                ),
            )
        self.capacity = capacity

    def functional(self, *, session) -> PreparedVision:
        self.patch_embed.projection.functional(session=session)
        for block in self.module.blocks:
            block.attn.functional(session=session)
            for name in ("gate_proj", "up_proj", "down_proj"):
                getattr(block.mlp, name).projection.functional(session=session)
        self.downsample.projection.functional(session=session)
        for name in ("proj", "gate_proj", "up_proj", "down_proj"):
            getattr(self.module.merger, name).projection.functional(session=session)
        self.scratch = self.metadata = None
        return self

    def __call__(self, pixels: torch.Tensor, metadata: VisionMetadata) -> torch.Tensor:
        module = self.module
        hidden = self.patch_embed(pixels)
        rope = module.rotary_pos_emb(hidden, metadata.position_ids)
        for block in module.blocks:
            hidden = block(hidden, cu_seqlens=metadata.cu_seqlens, position_embeddings=rope)
        hidden = module.post_layernorm(hidden)
        hidden = self.downsample(hidden.view(-1, 4096))
        output = module.merger(hidden)
        output.masked_fill_(
            (torch.arange(self.capacity // 4, device=pixels.device) >= metadata.num_patches // 4)[:, None],
            0,
        )
        return output
