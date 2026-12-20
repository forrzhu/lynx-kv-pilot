"""Ordinary PyTorch hierarchical context-cache codec for a Lynx-inspired pilot.

This implements the four mathematical stages of Algorithm 1, with explicitly
documented repairs/assumptions rather than claiming a packed kernel reproduction:

* The sign is taken from the centered value, not nonnegative page-normalized X.
* Bias extraction can produce magnitude 8; anchors therefore use int8 storage
  (range -9..8), retaining the equation without pretending it fits one nibble.
* Both streams are physically int8; no transfer-size or kernel-speed claim.
* P=256, C=32; alpha=100 and epsilon=1e-8 are pilot assumptions.
* Metadata and codec arithmetic are FP32; decoded cache uses the input dtype.
* Incomplete pages/chunks use masks, so padding never changes their statistics.

Source: https://arxiv.org/html/2607.01831v1#S4.SS1
"""

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn.functional as F


@dataclass
class EncodedTensor:
    anchor: torch.Tensor
    residual: torch.Tensor
    gamma_min: torch.Tensor
    gamma_scale: torch.Tensor
    mu: torch.Tensor
    sigma: torch.Tensor
    original_shape: tuple[int, ...]
    original_dtype: torch.dtype
    page_size: int
    chunk_size: int
    alpha: float
    epsilon: float


def split_indices(indices: torch.Tensor, signs: torch.Tensor):
    """Apply paper bias/extraction, preserving negative zero in the anchor.

    I is an integer magnitude in [0,127]. S is +/-1, including +1 for exact
    zero. The returned correction is a*16-I, so full reconstruction subtracts
    it. There is no saturation of a=8 at I>=121.
    """
    i = indices.to(torch.int16)
    s = signs.to(torch.int16)
    a = (i + 7) >> 4
    anchor = a * s + torch.minimum(s, torch.zeros_like(s))
    residual = (a << 4) - i
    return anchor.to(torch.int8), residual.to(torch.int8)


def unsplit_indices(anchor: torch.Tensor, residual: torch.Tensor | None):
    """Return sign and magnitude index from one or both streams."""
    q = anchor.to(torch.int16)
    sign = torch.where(q < 0, -torch.ones_like(q), torch.ones_like(q))
    a = torch.where(q < 0, -q - 1, q)
    magnitude = a << 4
    if residual is not None:
        magnitude = magnitude - residual.to(torch.int16)
    return sign, magnitude


@torch.no_grad()
def encode_tensor(
    tensor: torch.Tensor,
    page_size: int = 256,
    chunk_size: int = 32,
    alpha: float = 100.0,
    epsilon: float = 1e-8,
) -> EncodedTensor:
    """Encode a [batch, KV head, tokens, head dimension] context tensor."""
    if tensor.ndim != 4 or tensor.shape[2] < 1:
        raise ValueError("Expected a nonempty B,H,T,D cache tensor")
    if not tensor.is_floating_point():
        raise TypeError("Cache input must be floating point")
    if page_size <= 0 or chunk_size <= 0 or page_size % chunk_size:
        raise ValueError("page_size must be a positive multiple of chunk_size")
    if alpha <= 0 or epsilon <= 0:
        raise ValueError("alpha and epsilon must be positive")
    b, h, t, d = tensor.shape
    pages = (t + page_size - 1) // page_size
    # Each batch/head/dimension is a separate channel along the token axis.
    channels = tensor.detach().permute(0, 1, 3, 2).reshape(b * h * d, t).float()
    values = F.pad(channels, (0, pages * page_size - t)).reshape(-1, pages, page_size)
    valid = (torch.arange(pages * page_size, device=tensor.device) < t).reshape(1, pages, page_size)
    gamma_min = values.masked_fill(~valid, float("inf")).amin(dim=-1, keepdim=True)
    gamma_max = values.masked_fill(~valid, -float("inf")).amax(dim=-1, keepdim=True)
    gamma_scale = gamma_max - gamma_min
    normalized = (values - gamma_min) / (gamma_scale + epsilon)
    chunks = normalized.reshape(-1, pages, page_size // chunk_size, chunk_size)
    valid_chunks = valid.reshape(1, pages, page_size // chunk_size, chunk_size)
    counts = valid_chunks.sum(dim=-1, keepdim=True).clamp_min(1)
    mu = chunks.masked_fill(~valid_chunks, 0).sum(dim=-1, keepdim=True) / counts
    centered = chunks - mu
    sigma = centered.abs().masked_fill(~valid_chunks, 0).amax(dim=-1, keepdim=True)
    final = centered / (sigma + epsilon)
    transformed = torch.log1p(alpha * final.abs()) / math.log1p(alpha) * 127
    # torch.round is round-to-nearest, ties-to-even. +7 below is the paper's
    # separate round-half-down extraction bias, not the quantizer rounding.
    indices = transformed.round().clamp(0, 127).to(torch.int16)
    signs = torch.where(centered < 0, -torch.ones_like(indices), torch.ones_like(indices))
    anchor, residual = split_indices(indices, signs)
    anchor = anchor.masked_fill(~valid_chunks, 0)
    residual = residual.masked_fill(~valid_chunks, 0)
    return EncodedTensor(
        anchor=anchor,
        residual=residual,
        gamma_min=gamma_min,
        gamma_scale=gamma_scale,
        mu=mu,
        sigma=sigma,
        original_shape=tuple(tensor.shape),
        original_dtype=tensor.dtype,
        page_size=page_size,
        chunk_size=chunk_size,
        alpha=float(alpha),
        epsilon=float(epsilon),
    )


@torch.no_grad()
def decode_tensor(encoded: EncodedTensor, full: bool) -> torch.Tensor:
    """Rebuild an independent cache tensor from anchor or anchor+residual."""
    sign, magnitude = unsplit_indices(encoded.anchor, encoded.residual if full else None)
    final = torch.expm1(magnitude.float() / 127 * math.log1p(encoded.alpha)) / encoded.alpha
    centered = sign.float() * final * (encoded.sigma + encoded.epsilon)
    normalized = (centered + encoded.mu).flatten(-2)
    values = normalized * (encoded.gamma_scale + encoded.epsilon) + encoded.gamma_min
    b, h, t, d = encoded.original_shape
    channels = values.flatten(-2)[..., :t]
    return channels.reshape(b, h, d, t).permute(0, 1, 3, 2).contiguous().to(encoded.original_dtype)


@torch.no_grad()
def encode_cache(cache, **kwargs):
    """Encode a legacy tuple of (key,value) layer tensors once."""
    return tuple((encode_tensor(k, **kwargs), encode_tensor(v, **kwargs)) for k, v in cache)


@torch.no_grad()
def decode_cache(encoded_cache, full: bool):
    """Create fresh legacy layer tuples, never mutating encoded streams."""
    return tuple((decode_tensor(k, full), decode_tensor(v, full)) for k, v in encoded_cache)


def summarize_cache(encoded_cache) -> dict[str, Any]:
    """Return physical storage accounting and assumptions (may synchronize)."""
    tensors = [entry for layer in encoded_cache for entry in layer]
    first = tensors[0]
    nbytes = lambda x: x.numel() * x.element_size()
    fields = ("gamma_min", "gamma_scale", "mu", "sigma")
    valid_elements = sum(math.prod(x.original_shape) for x in tensors)
    # Invalid padded entries are explicitly encoded as zero, so none can be an
    # endpoint overflow. Count against actual elements, not padded stream size.
    anchor_endpoint_elements = sum(
        int(((x.anchor == 8) | (x.anchor == -9)).sum().item()) for x in tensors
    )
    return {
        "name": "Lynx-inspired pilot hierarchical logarithmic split stream",
        "page_size": first.page_size,
        "chunk_size": first.chunk_size,
        "alpha": first.alpha,
        "epsilon": first.epsilon,
        "quantizer_rounding": "torch.round: nearest, ties-to-even",
        "extraction": "a=(I+7)>>4; anchor=a*S+min(S,0); residual=16*a-I",
        "sign": "centered residual sign, +1 for zero; repairs Algorithm 1 line 15",
        "anchor_decode_index": "16*a, including possible index 128",
        "full_decode_index": "16*a-residual, exactly recovering I in [0,127]",
        "anchor_dtype": "int8 unpacked; magnitude 8 permitted",
        "residual_dtype": "int8 unpacked; logical signed correction [-8,7]",
        "metadata_dtype": "float32",
        "reconstructed_dtype": str(first.original_dtype),
        "tail_handling": "invalid padded page/chunk positions excluded from all statistics; removed on decode",
        "layers": len(encoded_cache),
        "original_shape_per_tensor": list(first.original_shape),
        "source_bytes": sum(math.prod(x.original_shape) * torch.tensor([], dtype=x.original_dtype).element_size() for x in tensors),
        "anchor_physical_bytes": sum(nbytes(x.anchor) for x in tensors),
        "residual_physical_bytes": sum(nbytes(x.residual) for x in tensors),
        "metadata_physical_bytes": sum(nbytes(getattr(x, field)) for x in tensors for field in fields),
        "anchor_observed_min": min(int(x.anchor.min().item()) for x in tensors),
        "anchor_observed_max": max(int(x.anchor.max().item()) for x in tensors),
        "valid_elements": valid_elements,
        "anchor_magnitude8_elements": anchor_endpoint_elements,
        "anchor_magnitude8_fraction": anchor_endpoint_elements / valid_elements,
        "residual_observed_min": min(int(x.residual.min().item()) for x in tensors),
        "residual_observed_max": max(int(x.residual.max().item()) for x in tensors),
        "packed": False,
        "network_measured": False,
    }
