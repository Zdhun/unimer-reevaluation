import numpy as np
import torch
from conftest import needs_data

from unimer_repro.data import LABELS, build_inputs, load_meld, make_subset
from unimer_repro.loss_metrics import UniMERLoss, effective_number_weights, scores
from unimer_repro.model import MeanPooling, PrototypeAttentionPooling, SingleHeadAttentionPooling


def _H():
    torch.manual_seed(0)
    H = torch.randn(2, 10, 32)
    mask = torch.ones(2, 10)
    mask[0, 6:] = 0
    return H, mask


def test_prototype_attention_sums_to_one_and_ignores_padding():
    H, mask = _H()
    out, alpha = PrototypeAttentionPooling(32, 7)(H, mask)
    assert out.shape == (2, 32) and alpha.shape == (2, 7, 10)
    assert torch.allclose(alpha.sum(-1), torch.ones(2, 7), atol=1e-5)
    assert alpha[0, :, 6:].abs().max() < 1e-6


def test_single_head_and_mean():
    H, mask = _H()
    for pool in (SingleHeadAttentionPooling(32), MeanPooling(32)):
        out, alpha = pool(H, mask)
        assert out.shape == (2, 32)
        assert torch.allclose(alpha.sum(-1), torch.ones(2, 1), atol=1e-5)
        assert alpha[0, :, 6:].abs().max() < 1e-6


def test_padding_does_not_change_output():
    torch.manual_seed(1)
    pool = PrototypeAttentionPooling(32, 7).eval()
    H = torch.randn(1, 6, 32)
    a, _ = pool(H, torch.ones(1, 6))
    Hp = torch.cat([H, torch.randn(1, 4, 32) * 100], 1)
    b, _ = pool(Hp, torch.cat([torch.ones(1, 6), torch.zeros(1, 4)], 1))
    assert torch.allclose(a, b, atol=1e-4)


def test_effective_number_weights():
    w = effective_number_weights([4710, 268])
    assert w[1] > w[0] and np.isclose(w.mean(), 1.0)
    raw = (1 - 0.9999) / (1 - 0.9999 ** np.array([4710, 268]))
    assert np.isclose(w[1] / w[0], raw[1] / raw[0])


def test_loss_kl_zero_for_uniform_logits():
    crit = UniMERLoss(smoothing=0.0, lambda_kl=1.0)
    crit_ce = UniMERLoss(smoothing=0.0, lambda_kl=0.0)
    logits, y = torch.zeros(3, 7), torch.tensor([0, 1, 2])
    assert torch.isclose(crit(logits, y), crit_ce(logits, y))


def test_macro_f1_counts_all_seven_classes():
    s = scores([0, 0, 1], [0, 0, 1])
    assert np.isclose(s["mf1"], 2 / 7)  # classes absentes comptent pour 0 (zero_division=0)


@needs_data
def test_meld_counts_match_paper_table2():
    tr = load_meld("train")
    vc = tr["Emotion"].value_counts()
    assert len(tr) == 9989 and vc["neutral"] == 4710 and vc["fear"] == 268 and vc["disgust"] == 271
    assert set(vc.index) == set(LABELS)


@needs_data
def test_context_same_dialogue_only():
    full = load_meld("train")
    sub = full[(full.Dialogue_ID == 0) & (full.Utterance_ID == 0)]
    assert build_inputs(full, sub, 3)[0].startswith("[CTX] none [UTT]")
    sub = make_subset(full, 50)
    assert all(t.startswith("[CTX]") and t.endswith("[SEP]") for t in build_inputs(full, sub, 3))
