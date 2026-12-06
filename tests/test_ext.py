import numpy as np
import torch
from conftest import needs_data

from unimer_repro.data_ext import build_split
from unimer_repro.model_ext import (AnchoredPrototypePooling, EmotionClassifierExt, MultiHeadAttentionPooling,
                                    PrototypePoolingT10)


def _H():
    torch.manual_seed(0)
    H = torch.randn(2, 10, 32)
    mask = torch.ones(2, 10)
    mask[0, 6:] = 0
    return H, mask


def test_ext_poolings_shapes_masks_and_sums():
    H, mask = _H()
    for cls, out_dim in ((PrototypePoolingT10, 32), (MultiHeadAttentionPooling, 32), (AnchoredPrototypePooling, 7)):
        pool = cls(32, 7, proj_dim=16, mlp_hidden=8)
        out, alpha = pool(H, mask)
        assert out.shape == (2, out_dim) and alpha.shape == (2, 7, 10)
        assert torch.allclose(alpha.sum(-1), torch.ones(2, 7), atol=1e-5)
        assert alpha[0, :, 6:].abs().max() < 1e-6


def test_table10_mlp_bottleneck():
    pool = PrototypePoolingT10(64, 7, proj_dim=256, mlp_hidden=256)
    assert pool.mlp[0].in_features == 7 * 64 and pool.mlp[0].out_features == 256
    assert pool.mlp[-1].out_features == 64 and pool.prototypes.shape == (7, 256)


def test_anchored_logit_k_depends_only_on_head_k():
    torch.manual_seed(0)
    pool = AnchoredPrototypePooling(16, 7, proj_dim=8, mlp_hidden=8).eval()
    H, mask = torch.randn(1, 5, 16, requires_grad=True), torch.ones(1, 5)
    logits, alpha = pool(H, mask)
    ctx = torch.einsum("bkt,btd->bkd", alpha, H)
    g = torch.autograd.grad(logits[0, 3], ctx, retain_graph=True, allow_unused=True)
    # le logit 3 est fonction de c_3 uniquement : on le vérifie via la structure (u_k, shared)
    z = pool.shared(ctx)
    manual = (z * pool.u).sum(-1) + pool.b
    assert torch.allclose(manual, logits, atol=1e-6)


def test_classifier_ext_direct_logits():
    class BB(torch.nn.Module):
        def forward(self, input_ids, attention_mask):
            return type("O", (), {"last_hidden_state": torch.randn(*input_ids.shape, 12)})()
    for pooling in ("prototype", "multihead", "anchored", "mean"):
        m = EmotionClassifierExt(BB(), 12, 7, pooling, proj_dim=4, mlp_hidden=4)
        logits, _ = m(torch.zeros(3, 5, dtype=torch.long), torch.ones(3, 5))
        assert logits.shape == (3, 7)


@needs_data
def test_meld_jsonl_matches_csv_counts():
    for split, n in (("train", 9989), ("dev", 1109), ("test", 2610)):
        x, y, _ = build_split("meld", split, 3)
        assert len(x) == n and len(y) == n
    x, _, _ = build_split("meld", "test", 40)
    assert all(t.startswith("[CTX]") and t.endswith("[SEP]") for t in x)
