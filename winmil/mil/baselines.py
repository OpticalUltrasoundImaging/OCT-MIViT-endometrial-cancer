# Copied verbatim from OCT_Phase2/top1_final_handoff_v1/reviewer_R1_3_3/baseline_models.py (R1.3(3) baselines).
"""Established MIL and sequence aggregators for Reviewer comment R1.3(3).

Every baseline shares the same front end as OCT-MIViT so that only the
aggregation mechanism differs:

    frozen FM embedding (3072-d, same cache)
      -> fold-specific PCA-initialised linear projector (512-d, learned at a
         10x lower learning rate, exactly as in OCT-MIViT)
      -> method-specific instance layer / aggregator
      -> bag embedding  [+ 32-d clinical-metadata embedding, late fusion]
      -> classifier head (same 2-layer head as OCT-MIViT)

Padding is handled with explicit masks in every model, so a bag's prediction
never depends on the other bags in its mini-batch.

Implemented methods (key -> reference):
    mean_pool    embedding-level mean pooling            (Ilse et al., ICML 2018)
    max_pool     embedding-level max pooling             (Ilse et al., ICML 2018)
    abmil        gated-attention MIL                     (Ilse et al., ICML 2018)
    dsmil        dual-stream MIL, binary form            (Li et al., CVPR 2021)
    clam_sb      CLAM single-branch                      (Lu et al., Nat BME 2021)
    transmil     TransMIL (TPT + PPEG)                   (Shao et al., NeurIPS 2021)
    lossattn     loss-based attention MIL                (Shi et al., AAAI 2020)
    bigru        bidirectional GRU along the pullback
    bilstm       bidirectional LSTM along the pullback
    tcn1d        temporal (dilated) 1-D CNN along the pullback
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence

MODEL_KEYS = [
    "mean_pool",
    "max_pool",
    "abmil",
    "dsmil",
    "clam_sb",
    "transmil",
    "lossattn",
    "bigru",
    "bilstm",
    "tcn1d",
]

DISPLAY_NAMES = {
    "mean_pool": "Mean pooling",
    "max_pool": "Max pooling",
    "abmil": "ABMIL (gated attention)",
    "dsmil": "DSMIL",
    "clam_sb": "CLAM-SB",
    "transmil": "TransMIL",
    "lossattn": "Loss-based attention MIL",
    "bigru": "BiGRU (pullback order)",
    "bilstm": "BiLSTM (pullback order)",
    "tcn1d": "Temporal 1D-CNN (pullback order)",
}

# Methods whose aggregator uses the order of B-scans along the pullback.
ORDER_AWARE = {"transmil", "bigru", "bilstm", "tcn1d"}


def masked_softmax(logits: torch.Tensor, mask: torch.Tensor, dim: int = 1) -> torch.Tensor:
    return torch.softmax(logits.masked_fill(~mask, float("-inf")), dim=dim)


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.unsqueeze(-1).to(values.dtype)
    return (values * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


def masked_max(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return values.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(dim=1).values


class BaselineMIL(nn.Module):
    """Shared front end, metadata fusion and classifier head."""

    #: weights of (bag classification loss, method-specific auxiliary loss)
    loss_weights: tuple[float, float] = (1.0, 0.0)
    uses_shared_head = True

    def __init__(
        self,
        input_dim: int,
        pca_components: np.ndarray,
        pca_mean: np.ndarray,
        metadata_dim: int,
        use_metadata: bool,
        projection_dim: int = 512,
        hidden_dim: int = 512,
        dropout: float = 0.1,
        head_hidden: int = 128,
        head_dropout: float = 0.2,
        metadata_embedding_dim: int = 32,
        max_instances: int = 150,
    ):
        super().__init__()
        if pca_components.shape != (projection_dim, input_dim):
            raise ValueError(
                f"PCA components must be {(projection_dim, input_dim)}, got {pca_components.shape}"
            )
        if pca_mean.shape != (input_dim,):
            raise ValueError(f"PCA mean must be {(input_dim,)}, got {pca_mean.shape}")
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.use_metadata = bool(use_metadata)
        self.metadata_dim = int(metadata_dim)
        self.dropout = float(dropout)
        self.head_hidden = int(head_hidden)
        self.head_dropout = float(head_dropout)
        self.max_instances = int(max_instances)
        self.metadata_embedding_dim = int(metadata_embedding_dim) if use_metadata else 0

        # Identical PCA initialisation to OCT-MIViT (mil_core.OCTMIViT).
        self.input_projection = nn.Linear(input_dim, projection_dim, bias=True)
        weight = torch.from_numpy(pca_components.astype(np.float32, copy=False))
        mean = torch.from_numpy(pca_mean.astype(np.float32, copy=False))
        with torch.no_grad():
            self.input_projection.weight.copy_(weight)
            self.input_projection.bias.copy_(-(mean @ weight.T))

        self.instance_encoder = nn.Sequential(
            nn.Linear(projection_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout)
        )
        if self.use_metadata:
            # Same MLP shape as OCT-MIViT's metadata encoder (4 -> 64 -> d), here
            # mapped directly to the 32-d classifier-side metadata embedding.
            self.metadata_encoder = nn.Sequential(
                nn.Linear(metadata_dim, max(64, metadata_dim * 4)),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(max(64, metadata_dim * 4), metadata_embedding_dim),
            )
        self.classifier: nn.Module | None = None

    # ----------------------------------------------------------------- helpers
    def build_head(self, bag_dim: int) -> None:
        self.classifier = nn.Sequential(
            nn.Linear(bag_dim + self.metadata_embedding_dim, self.head_hidden),
            nn.GELU(),
            nn.Dropout(self.head_dropout),
            nn.Linear(self.head_hidden, 2),
        )

    def finalize(self) -> None:
        """Xavier init for every Linear except the PCA projector (as OCT-MIViT)."""
        for module in self.modules():
            if isinstance(module, nn.Linear) and module is not self.input_projection:
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def encode_metadata(self, metadata: torch.Tensor | None, batch: int) -> torch.Tensor | None:
        if not self.use_metadata:
            return None
        if metadata is None or metadata.shape != (batch, self.metadata_dim):
            raise ValueError("Metadata enabled but missing or of the wrong shape")
        return self.metadata_encoder(metadata)

    def classify(self, bag: torch.Tensor, meta: torch.Tensor | None) -> torch.Tensor:
        assert self.classifier is not None
        if meta is not None:
            bag = torch.cat([bag, meta], dim=1)
        return self.classifier(bag)

    # ------------------------------------------------------------------ API
    def aggregate(
        self, h: torch.Tensor, mask: torch.Tensor, meta: torch.Tensor | None, labels: torch.Tensor | None
    ) -> dict[str, Any]:
        raise NotImplementedError

    def forward(
        self,
        instances: torch.Tensor,
        mask: torch.Tensor,
        metadata: torch.Tensor | None,
        labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if instances.shape[-1] != self.input_dim:
            raise ValueError(f"Expected feature dim {self.input_dim}, got {instances.shape[-1]}")
        if not bool(mask.any(dim=1).all()):
            raise ValueError("Every bag must contain at least one valid instance")
        h = self.instance_encoder(self.input_projection(instances))
        h = h * mask.unsqueeze(-1).to(h.dtype)  # padded tokens are exactly zero
        meta = self.encode_metadata(metadata, instances.shape[0])
        out = self.aggregate(h, mask, meta, labels)
        if "logits" not in out:
            out["logits"] = self.classify(out["bag_embedding"], meta)
        if "auxiliary_loss" not in out:
            out["auxiliary_loss"] = out["logits"].sum() * 0.0
        return out


# --------------------------------------------------------------------------
# Permutation-invariant MIL baselines
# --------------------------------------------------------------------------
class MeanPoolMIL(BaselineMIL):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.build_head(self.hidden_dim)
        self.finalize()

    def aggregate(self, h, mask, meta, labels):
        return {"bag_embedding": masked_mean(h, mask)}


class MaxPoolMIL(BaselineMIL):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.build_head(self.hidden_dim)
        self.finalize()

    def aggregate(self, h, mask, meta, labels):
        return {"bag_embedding": masked_max(h, mask)}


class GatedAttention(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float = 0.0):
        super().__init__()
        self.v = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Dropout(dropout))
        self.u = nn.Sequential(nn.Linear(dim, hidden), nn.Sigmoid(), nn.Dropout(dropout))
        self.w = nn.Linear(hidden, 1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.w(self.v(h) * self.u(h)).squeeze(-1)


class ABMIL(BaselineMIL):
    """Gated attention-based MIL (Ilse et al. 2018): L = 512, D = 128."""

    def __init__(self, attention_hidden: int = 128, **kw):
        super().__init__(**kw)
        self.attention = GatedAttention(self.hidden_dim, attention_hidden)
        self.build_head(self.hidden_dim)
        self.finalize()

    def aggregate(self, h, mask, meta, labels):
        a = masked_softmax(self.attention(h), mask)
        return {"bag_embedding": torch.bmm(a.unsqueeze(1), h).squeeze(1), "attention": a}


class DSMIL(BaselineMIL):
    """Dual-stream MIL (Li et al. 2021), binary formulation (num_classes = 1).

    Stream 1: instance classifier; the max-scoring (critical) instance gives the
    max-pooling prediction. Stream 2: attention of every instance to the
    critical instance in a learned query space; v = identity (passing_v=False,
    the reference default). Loss = 0.5 * bag loss + 0.5 * max-instance BCE.
    The original Conv1d bag classifier is replaced by the shared head so that
    metadata is fused identically to the other baselines.
    """

    loss_weights = (0.5, 0.5)

    def __init__(self, query_dim: int = 128, **kw):
        super().__init__(**kw)
        self.instance_classifier = nn.Linear(self.hidden_dim, 1)
        self.query = nn.Sequential(
            nn.Linear(self.hidden_dim, query_dim), nn.ReLU(), nn.Linear(query_dim, query_dim), nn.Tanh()
        )
        self.query_dim = query_dim
        self.build_head(self.hidden_dim)
        self.finalize()

    def aggregate(self, h, mask, meta, labels):
        scores = self.instance_classifier(h).squeeze(-1).masked_fill(~mask, float("-inf"))
        critical = scores.argmax(dim=1)
        batch_index = torch.arange(h.shape[0], device=h.device)
        q = self.query(h)
        q_critical = q[batch_index, critical]
        similarity = torch.bmm(q, q_critical.unsqueeze(-1)).squeeze(-1) / math.sqrt(self.query_dim)
        a = masked_softmax(similarity, mask)
        bag = torch.bmm(a.unsqueeze(1), h).squeeze(1)
        out: dict[str, Any] = {"bag_embedding": bag, "attention": a}
        if labels is not None:
            max_score = scores[batch_index, critical]
            out["auxiliary_loss"] = F.binary_cross_entropy_with_logits(max_score, labels.to(max_score.dtype))
        return out


class CLAMSB(BaselineMIL):
    """CLAM single-branch (Lu et al. 2021), 'small' size: 512 -> 256 gated attention.

    Instance-level clustering: for a bag of class y, the class-y instance
    classifier is trained to label the k highest-attention instances positive
    and the k lowest-attention instances negative (in-class evaluation only,
    subtyping = False, as in the reference for binary tasks). Instance loss =
    cross-entropy; total = 0.7 * bag + 0.3 * instance (reference defaults).
    """

    loss_weights = (0.7, 0.3)

    def __init__(self, attention_hidden: int = 256, k_sample: int = 8, **kw):
        super().__init__(**kw)
        self.attention = GatedAttention(self.hidden_dim, attention_hidden, dropout=self.dropout)
        self.instance_classifiers = nn.ModuleList([nn.Linear(self.hidden_dim, 2) for _ in range(2)])
        self.k_sample = int(k_sample)
        self.build_head(self.hidden_dim)
        self.finalize()

    def aggregate(self, h, mask, meta, labels):
        a = masked_softmax(self.attention(h), mask)
        bag = torch.bmm(a.unsqueeze(1), h).squeeze(1)
        out: dict[str, Any] = {"bag_embedding": bag, "attention": a}
        if labels is not None:
            k = min(self.k_sample, int(mask.sum(dim=1).min().item()) // 2)
            if k >= 1:
                top = a.masked_fill(~mask, float("-inf")).topk(k, dim=1).indices
                bottom = a.masked_fill(~mask, float("inf")).topk(k, dim=1, largest=False).indices
                chosen = torch.cat([top, bottom], dim=1)
                selected = torch.gather(h, 1, chosen.unsqueeze(-1).expand(-1, -1, h.shape[-1]))
                logits0 = self.instance_classifiers[0](selected)
                logits1 = self.instance_classifiers[1](selected)
                use_one = (labels == 1).view(-1, 1, 1)
                logits = torch.where(use_one, logits1, logits0)
                targets = torch.cat(
                    [torch.ones_like(top), torch.zeros_like(bottom)], dim=1
                )
                out["auxiliary_loss"] = F.cross_entropy(logits.reshape(-1, 2), targets.reshape(-1))
        return out


class LossAttentionMIL(BaselineMIL):
    """Loss-based attention MIL (Shi et al., AAAI 2020).

    One fully connected classifier W is shared by instances and the bag. The
    attention weight of an instance is derived from the exponentiated outputs
    of W (the softmax/cross-entropy normaliser):
        alpha_k = sum_c exp(z_kc) / sum_j sum_c exp(z_jc),  z_k = W h_k + b
    bag logits = W (sum_k alpha_k h_k) + b.
    Regulariser: attention-weighted instance cross-entropy with the bag label,
        L_inst = sum_k alpha_k * CE(z_k, Y).
    Total = L_bag + 0.5 * L_inst. The temporal-ensembling consistency term of
    the original paper is not used. Metadata (32-d) is concatenated to every
    instance and to the bag embedding before W so the classifier stays shared.
    """

    loss_weights = (1.0, 0.5)
    uses_shared_head = False

    def __init__(self, **kw):
        super().__init__(**kw)
        self.shared_classifier = nn.Linear(self.hidden_dim + self.metadata_embedding_dim, 2)
        self.finalize()

    def aggregate(self, h, mask, meta, labels):
        if meta is not None:
            instance_input = torch.cat([h, meta.unsqueeze(1).expand(-1, h.shape[1], -1)], dim=-1)
        else:
            instance_input = h
        instance_logits = self.shared_classifier(instance_input)
        a = masked_softmax(torch.logsumexp(instance_logits, dim=-1), mask)
        bag = torch.bmm(a.unsqueeze(1), h).squeeze(1)
        bag_input = torch.cat([bag, meta], dim=1) if meta is not None else bag
        out: dict[str, Any] = {
            "bag_embedding": bag,
            "attention": a,
            "logits": self.shared_classifier(bag_input),
        }
        if labels is not None:
            per_instance = F.cross_entropy(
                instance_logits.reshape(-1, 2),
                labels.repeat_interleave(h.shape[1]),
                reduction="none",
            ).view(h.shape[0], h.shape[1])
            out["auxiliary_loss"] = (a * per_instance.masked_fill(~mask, 0.0)).sum(dim=1).mean()
        return out


# --------------------------------------------------------------------------
# Order-aware aggregators (instances sorted along the pullback direction)
# --------------------------------------------------------------------------
class TransLayer(nn.Module):
    def __init__(self, dim: int, heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        y = self.norm(x)
        y, _ = self.attention(y, y, y, key_padding_mask=key_padding_mask, need_weights=False)
        return x + y


class PPEG(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.proj7 = nn.Conv2d(dim, dim, 7, 1, 3, groups=dim)
        self.proj5 = nn.Conv2d(dim, dim, 5, 1, 2, groups=dim)
        self.proj3 = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)

    def forward(self, tokens: torch.Tensor, side: int) -> torch.Tensor:
        b, n, c = tokens.shape
        grid = tokens.transpose(1, 2).reshape(b, c, side, side)
        grid = self.proj7(grid) + grid + self.proj5(grid) + self.proj3(grid)
        return grid.flatten(2).transpose(1, 2)


class TransMIL(BaselineMIL):
    """TransMIL (Shao et al. 2021): fc -> square grid -> [CLS] -> TransLayer ->
    PPEG -> TransLayer -> LayerNorm -> CLS embedding.

    Adaptations for mini-batches of variable-length bags (documented):
      * exact multi-head softmax attention instead of the Nystrom approximation
        (bags hold <= 150 instances, so the approximation is unnecessary);
      * a fixed grid side ceil(sqrt(max_instances)) = 13 for every bag; padded
        cells are masked in attention and zeroed before/after PPEG instead of
        being filled with duplicated tokens, so predictions are independent of
        the mini-batch composition. Instances are laid out in pullback order.
    """

    def __init__(self, heads: int = 8, **kw):
        super().__init__(**kw)
        self.side = int(math.ceil(math.sqrt(self.max_instances)))
        self.cls_token = nn.Parameter(torch.randn(1, 1, self.hidden_dim))
        self.layer1 = TransLayer(self.hidden_dim, heads, dropout=0.1)
        self.ppeg = PPEG(self.hidden_dim)
        self.layer2 = TransLayer(self.hidden_dim, heads, dropout=0.1)
        self.norm = nn.LayerNorm(self.hidden_dim)
        self.build_head(self.hidden_dim)
        self.finalize()

    def aggregate(self, h, mask, meta, labels):
        b, n, c = h.shape
        cells = self.side * self.side
        if n > cells:
            raise ValueError(f"TransMIL grid holds {cells} instances, bag has {n}")
        tokens = F.pad(h, (0, 0, 0, cells - n))
        valid = F.pad(mask, (0, cells - n), value=False)
        keep = valid.unsqueeze(-1).to(h.dtype)
        x = torch.cat([self.cls_token.expand(b, -1, -1), tokens], dim=1)
        padding = torch.cat([torch.zeros((b, 1), dtype=torch.bool, device=h.device), ~valid], dim=1)
        x = self.layer1(x, padding)
        cls, feat = x[:, :1], x[:, 1:] * keep
        feat = self.ppeg(feat, self.side) * keep
        x = self.layer2(torch.cat([cls, feat], dim=1), padding)
        return {"bag_embedding": self.norm(x)[:, 0]}


class RecurrentMIL(BaselineMIL):
    """Single-layer bidirectional GRU/LSTM over B-scans in pullback order.

    Bag embedding = concatenated final forward and backward hidden states
    (2 x 256). Packed sequences make the result independent of padding.
    """

    def __init__(self, cell: str = "gru", rnn_hidden: int = 256, **kw):
        super().__init__(**kw)
        rnn_class = {"gru": nn.GRU, "lstm": nn.LSTM}[cell]
        self.cell = cell
        self.rnn = rnn_class(self.hidden_dim, rnn_hidden, batch_first=True, bidirectional=True)
        self.build_head(2 * rnn_hidden)
        self.finalize()

    def aggregate(self, h, mask, meta, labels):
        lengths = mask.sum(dim=1).to("cpu", torch.int64)
        packed = pack_padded_sequence(h, lengths, batch_first=True, enforce_sorted=False)
        _, state = self.rnn(packed)
        hidden = state[0] if self.cell == "lstm" else state
        return {"bag_embedding": torch.cat([hidden[0], hidden[1]], dim=1)}


class TemporalCNNMIL(BaselineMIL):
    """Dilated temporal 1-D CNN over B-scans in pullback order.

    Three Conv1d blocks (kernel 5, dilation 1/2/4, 256 channels, residual from
    block 2), padded positions re-zeroed after every block so that padding acts
    exactly like the sequence boundary. Bag embedding = [masked mean, masked
    max] of the last feature map (512-d).
    """

    def __init__(self, channels: int = 256, kernel: int = 5, **kw):
        super().__init__(**kw)
        self.blocks = nn.ModuleList()
        in_channels = self.hidden_dim
        for dilation in (1, 2, 4):
            self.blocks.append(
                nn.Conv1d(in_channels, channels, kernel, padding=dilation * (kernel - 1) // 2, dilation=dilation)
            )
            in_channels = channels
        self.block_dropout = nn.Dropout(self.dropout)
        self.build_head(2 * channels)
        self.finalize()

    @staticmethod
    def conv_as_matmul(x: torch.Tensor, conv: nn.Conv1d) -> torch.Tensor:
        """Exactly conv(x) (stride 1, 'same' padding) computed as one tensor contraction.

        The pipeline sets cudnn.deterministic = True, under which cuDNN falls back to
        very slow kernels for dilated Conv1d (~30x slower than every other baseline).
        The contraction is deterministic and fast; parameters stay in the nn.Conv1d.
        """
        k, d, p = conv.kernel_size[0], conv.dilation[0], conv.padding[0]
        length = x.shape[-1]
        padded = F.pad(x, (p, p))
        taps = torch.stack([padded[:, :, i * d : i * d + length] for i in range(k)], dim=2)  # B,C,k,L
        out = torch.einsum("bckl,ock->bol", taps, conv.weight)
        return out + conv.bias.view(1, -1, 1)

    def aggregate(self, h, mask, meta, labels):
        keep = mask.unsqueeze(1).to(h.dtype)
        x = h.transpose(1, 2)
        for index, conv in enumerate(self.blocks):
            y = self.block_dropout(F.gelu(self.conv_as_matmul(x, conv))) * keep
            x = x + y if index > 0 else y
        x = x.transpose(1, 2)
        return {"bag_embedding": torch.cat([masked_mean(x, mask), masked_max(x, mask)], dim=1)}


def build_model(
    key: str,
    *,
    input_dim: int,
    pca_components: np.ndarray,
    pca_mean: np.ndarray,
    metadata_dim: int,
    use_metadata: bool,
    projection_dim: int,
    dropout: float,
    max_instances: int,
) -> BaselineMIL:
    common = dict(
        input_dim=input_dim,
        pca_components=pca_components,
        pca_mean=pca_mean,
        metadata_dim=metadata_dim,
        use_metadata=use_metadata,
        projection_dim=projection_dim,
        dropout=dropout,
        max_instances=max_instances,
    )
    if key == "mean_pool":
        return MeanPoolMIL(**common)
    if key == "max_pool":
        return MaxPoolMIL(**common)
    if key == "abmil":
        return ABMIL(**common)
    if key == "dsmil":
        return DSMIL(**common)
    if key == "clam_sb":
        return CLAMSB(**common)
    if key == "transmil":
        return TransMIL(**common)
    if key == "lossattn":
        return LossAttentionMIL(**common)
    if key == "bigru":
        return RecurrentMIL(cell="gru", **common)
    if key == "bilstm":
        return RecurrentMIL(cell="lstm", **common)
    if key == "tcn1d":
        return TemporalCNNMIL(**common)
    raise ValueError(f"Unknown baseline '{key}'. Choose from {MODEL_KEYS}")


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))
