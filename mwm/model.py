"""The judge: a motion encoder and a marked-word text encoder that meet in one embedding space.

Motion: a temporal convolution network (6 residual blocks, dilations 1-32, receptive radius 63 frames) gives one
512-d vector per frame. It has no absolute position, so a gesture scores the same wherever it happens in the clip.

Text: T5-base reads the whole sentence. The tokens of the marked word are averaged into one vector, which then
attends to the rest of the sentence; a learned gate decides how much of that context to add. This is how the same
word in different sentences gets different vectors.

The score of frame t for a sentence is the cosine between the two (both are L2-normalised).
"""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class ResidualTemporalBlock(nn.Module):
    def __init__(self, width: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.conv = nn.Conv1d(width, width, kernel_size=3, padding=dilation, dilation=dilation)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        u = self.conv(self.norm(x).transpose(1, 2)).transpose(1, 2)
        return x + self.dropout(F.gelu(u))


class MotionEncoder(nn.Module):
    def __init__(self, motion_dim: int = 528, d_model: int = 512, dilations=(1, 2, 4, 8, 16, 32),
                 dropout: float = 0.1) -> None:
        super().__init__()
        self.motion_dim, self.d_model, self.dilations = int(motion_dim), int(d_model), tuple(int(d) for d in dilations)
        self.input = nn.Linear(motion_dim, d_model)
        self.mask_token = nn.Parameter(torch.zeros(d_model))
        self.blocks = nn.ModuleList([ResidualTemporalBlock(d_model, d, dropout) for d in self.dilations])
        self.output = nn.LayerNorm(d_model)

    def forward(self, motion: Tensor, masked: Tensor | None = None) -> Tensor:
        if motion.ndim != 3 or motion.shape[-1] != self.motion_dim:
            raise ValueError(f"motion must be B x T x {self.motion_dim}")
        x = self.input(motion)
        if masked is not None:
            x = torch.where(masked[:, :, None], self.mask_token, x)
        for b in self.blocks:
            x = b(x)
        return self.output(x)


class Judge(nn.Module):
    """Motion and text towers (T5 itself is held outside, see mwm.judge)."""

    def __init__(self, motion_dim: int = 528, text_hidden: int = 768, d_model: int = 512,
                 dilations=(1, 2, 4, 8, 16, 32), dropout: float = 0.1, text_heads: int = 4) -> None:
        super().__init__()
        self.motion_encoder = MotionEncoder(motion_dim, d_model, dilations, dropout)
        self.text_projection = nn.Linear(text_hidden, d_model)
        self.text_attention = nn.MultiheadAttention(d_model, text_heads, dropout=dropout, batch_first=True)
        self.text_gate = nn.Linear(2 * d_model, d_model)
        self.text_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def encode_motion_tokens(self, motion: Tensor) -> Tensor:
        """B x T x 528 -> B x T x 512, one unit vector per frame."""
        return F.normalize(self.motion_encoder(motion), dim=-1)

    def encode_text(self, states: Tensor, mask: Tensor, target_mask: Tensor) -> Tensor:
        """T5 states (B x L x 768), attention mask and marked-word mask -> B x 512 unit vectors."""
        p = self.text_projection(states)
        w = target_mask.float() * mask.float()
        if torch.any(w.sum(1) == 0):
            raise ValueError("each sentence needs at least one marked token")
        target = (p * w[:, :, None]).sum(1) / w.sum(1, keepdim=True)
        padding = (mask < 1) | (target_mask > 0)                # attend to the other words of the sentence only
        no_context = (~padding).sum(1) == 0
        safe = padding.clone(); safe[no_context, 0] = False
        ctx, _ = self.text_attention(target[:, None], p, p, key_padding_mask=safe, need_weights=False)
        ctx = torch.where(no_context[:, None], torch.zeros_like(ctx[:, 0]), ctx[:, 0])
        gate = torch.sigmoid(self.text_gate(torch.cat((target, ctx), -1)))
        return F.normalize(self.text_norm(target + gate * self.dropout(ctx)), dim=-1)

    @staticmethod
    def smooth_max(curves: Tensor, temperature: float = 0.07) -> Tensor:
        """Training-time pooling over frames: a soft maximum that does not depend on where the peak is."""
        n = torch.tensor(curves.shape[-1], device=curves.device, dtype=curves.dtype)
        return temperature * (torch.logsumexp(curves / temperature, -1) - torch.log(n))


class MaskedMotionReconstructor(nn.Module):
    """Pretraining: rebuild masked frames from their neighbours."""

    def __init__(self, encoder: MotionEncoder) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = nn.Linear(encoder.d_model, encoder.motion_dim)

    def forward(self, motion: Tensor, masked: Tensor) -> Tensor:
        return self.decoder(self.encoder(motion, masked))


def contiguous_mask(batch: int, frames: int, fraction: float, span: int, *, generator: torch.Generator,
                    device) -> Tensor:
    """Mask about `fraction` of the frames in spans of `span` frames, topped up with single frames."""
    target = max(1, round(frames * fraction))
    out = torch.zeros((batch, frames), dtype=torch.bool, device=device)
    n_starts = max(1, (target + span - 1) // span)
    for r in range(batch):
        for s in torch.randint(0, frames - span + 1, (n_starts,), generator=generator, device=device).tolist():
            out[r, s:s + span] = True
        if out[r].sum() < target:
            free = torch.nonzero(~out[r], as_tuple=False).flatten()
            order = torch.randperm(len(free), generator=generator, device=device)
            out[r, free[order[: target - int(out[r].sum())]]] = True
    return out
