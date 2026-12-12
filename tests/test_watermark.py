import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from src.watermark import KGWLogitsProcessor, WatermarkConfig, detect_ids, green_list_ids, z_score

V = 1000
ROOT = Path(__file__).resolve().parents[1]


def _green_set(prev, key, gamma, vocab=V):
    return set(green_list_ids(prev, key, vocab, gamma).tolist())


# hashing
class TestGreenList:
    @pytest.mark.parametrize("gamma", [0.25, 0.5])
    def test_shape_dtype_range_unique(self, gamma):
        ids = green_list_ids(17, 3, V, gamma)
        assert isinstance(ids, torch.Tensor)
        assert ids.dtype == torch.long and ids.dim() == 1 and ids.device.type == "cpu"
        assert len(ids) == int(gamma * V)
        assert len(set(ids.tolist())) == len(ids), "duplicate ids in green list"
        assert int(ids.min()) >= 0 and int(ids.max()) < V

    @pytest.mark.parametrize("gamma", [0.25, 0.5])
    def test_green_fraction_equals_gamma(self, gamma):
        for prev in (0, 1, 42, 999):
            assert len(_green_set(prev, 7, gamma)) / V == pytest.approx(gamma, abs=1 / V)

    def test_real_vocab_size(self):
        ids = green_list_ids(151000, 1, 151936, 0.25)
        assert len(ids) == int(0.25 * 151936) and int(ids.max()) < 151936

    def test_deterministic_same_process(self):
        for prev in (0, 5, 123):
            a = green_list_ids(prev, 11, V, 0.5)
            b = green_list_ids(prev, 11, V, 0.5)
            assert torch.equal(a, b)

    def test_deterministic_across_processes(self):
        code = ("from src.watermark import green_list_ids;"
                "print(green_list_ids(123, 5, 1000, 0.5)[:20].tolist())")
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             check=True, cwd=ROOT)
        assert out.stdout.strip() == str(green_list_ids(123, 5, V, 0.5)[:20].tolist())

    def test_does_not_touch_global_rng(self):
        state = torch.get_rng_state()
        green_list_ids(9, 2, V, 0.5)
        assert torch.equal(state, torch.get_rng_state()), "green_list_ids consumed the global RNG"

    @pytest.mark.parametrize("prev", [0, 1, 2, 500, 999])
    def test_different_keys_differ(self, prev):
        # prev=0 included on purpose, a naive key*prev seed would collide there
        lists = [_green_set(prev, k, 0.5) for k in (1, 2, 3, 4, 5)]
        for i in range(len(lists)):
            for j in range(i + 1, len(lists)):
                assert lists[i] != lists[j], f"keys {i + 1} and {j + 1} share a green list at prev={prev}"

    def test_different_prev_tokens_differ(self):
        seen = {}
        for prev in range(300):
            g = frozenset(_green_set(prev, 3, 0.5))
            assert g not in seen, f"prev={prev} and prev={seen.get(g)} share a green list (seed collision)"
            seen[g] = prev

    def test_fingerprint_matches_reference_machine(self):
        # recorded on my mac with torch 2.15.0. if this fails, randperm gives different green lists
        # on this machine -> install the same torch version
        expected = [49702, 100227, 143955, 94727, 26823, 116920, 9484, 94318]
        assert green_list_ids(123, 5, 151936, 0.5)[:8].tolist() == expected, f"torch {torch.__version__}"

    def test_key_overlap_is_random(self):
        """Two keys' green lists should overlap like independent random subsets (~gamma)."""
        a, b = _green_set(10, 1, 0.5), _green_set(10, 2, 0.5)
        assert len(a & b) / len(a) == pytest.approx(0.5, abs=0.08)


# processor
class TestProcessor:
    def _proc(self, key=3, gamma=0.5, delta=2.0):
        return KGWLogitsProcessor(WatermarkConfig(key=key, gamma=gamma, delta=delta, vocab_size=V))

    def test_green_get_delta_red_unchanged(self):
        torch.manual_seed(0)
        scores = torch.randn(1, V)
        input_ids = torch.tensor([[5, 8, 13]])
        out = self._proc(delta=2.0)(input_ids, scores.clone())
        green = _green_set(13, 3, 0.5)
        diff = (out - scores)[0]
        for t in range(V):
            assert diff[t].item() == pytest.approx(2.0 if t in green else 0.0, abs=1e-6)

    def test_batch_rows_use_own_prev_token(self):
        torch.manual_seed(1)
        scores = torch.randn(3, V)
        input_ids = torch.tensor([[1, 2], [1, 7], [1, 0]])
        out = self._proc(delta=1.5)(input_ids, scores.clone())
        for b, prev in enumerate([2, 7, 0]):
            green = torch.zeros(V, dtype=torch.bool)
            green[list(_green_set(prev, 3, 0.5))] = True
            diff = out[b] - scores[b]
            assert torch.allclose(diff[green], torch.full((int(green.sum()),), 1.5))
            assert torch.allclose(diff[~green], torch.zeros(int((~green).sum())))

    def test_shape_dtype_device_preserved(self):
        for dtype in (torch.float32, torch.float16):
            scores = torch.zeros(2, V, dtype=dtype)
            out = self._proc()(torch.tensor([[4], [9]]), scores)
            assert out.shape == (2, V) and out.dtype == dtype and out.device == scores.device

    def test_delta_zero_is_identity(self):
        scores = torch.randn(2, V)
        out = self._proc(delta=0.0)(torch.tensor([[4], [9]]), scores.clone())
        assert torch.equal(out, scores)

    def test_neg_inf_stays_neg_inf(self):
        scores = torch.full((1, V), float("-inf"))
        scores[0, :10] = 0.0
        out = self._proc()(torch.tensor([[3]]), scores.clone())
        assert torch.isinf(out[0, 10:]).all() and (out[0, 10:] < 0).all()

    def test_rejects_vocab_mismatch(self):
        with pytest.raises(ValueError):
            self._proc()(torch.tensor([[1]]), torch.zeros(1, V + 1))

    @pytest.mark.skipif(not torch.backends.mps.is_available() and not torch.cuda.is_available(),
                        reason="no accelerator")
    def test_accelerator_device(self):
        dev = "cuda" if torch.cuda.is_available() else "mps"
        scores = torch.zeros(2, V, device=dev)
        out = self._proc()(torch.tensor([[4], [9]], device=dev), scores)
        assert out.device.type == dev
        green = _green_set(4, 3, 0.5)
        assert sorted(torch.nonzero(out[0].cpu() > 1).flatten().tolist()) == sorted(green)


# detector (exact)
def _all_green_seq(key, gamma, T, start=7):
    """Sequence where every token is green given its predecessor (start is the context token)."""
    seq, prev = [], start
    for _ in range(T):
        tok = int(green_list_ids(prev, key, V, gamma)[0])
        seq.append(tok)
        prev = tok
    return seq


def _all_red_seq(key, gamma, T, start=7):
    seq, prev = [], start
    for _ in range(T):
        green = _green_set(prev, key, gamma)
        tok = next(t for t in range(V) if t not in green)
        seq.append(tok)
        prev = tok
    return seq


class TestZScoreExact:
    @pytest.mark.parametrize("gamma", [0.25, 0.5])
    def test_all_green(self, gamma):
        T = 50
        seq = _all_green_seq(4, gamma, T)
        z, n, g = z_score(seq, 4, gamma, V, context_token_id=7)
        assert (n, g) == (T, T)
        assert z == pytest.approx(math.sqrt(T * (1 - gamma) / gamma))

    @pytest.mark.parametrize("gamma", [0.25, 0.5])
    def test_all_red(self, gamma):
        T = 50
        seq = _all_red_seq(4, gamma, T)
        z, n, g = z_score(seq, 4, gamma, V, context_token_id=7)
        assert (n, g) == (T, 0)
        assert z == pytest.approx(-math.sqrt(T * gamma / (1 - gamma)))

    def test_without_context_first_token_not_scored(self):
        seq = [7] + _all_green_seq(4, 0.5, 20, start=7)
        z, n, g = z_score(seq, 4, 0.5, V, context_token_id=None)
        assert (n, g) == (20, 20)

    def test_context_token_is_used_for_first_token(self):
        seq = _all_green_seq(4, 0.5, 10, start=7)
        _, n, g = z_score(seq, 4, 0.5, V, context_token_id=7)
        assert (n, g) == (10, 10)

    def test_half_green(self):
        """10 green then 10 red tokens: |s|_G = 10, T = 20 -> z = (10 - 10)/sqrt(5) = 0."""
        green = _all_green_seq(4, 0.5, 10, start=7)
        red = _all_red_seq(4, 0.5, 10, start=green[-1])
        z, n, g = z_score(green + red, 4, 0.5, V, context_token_id=7)
        assert (n, g) == (20, 10) and z == pytest.approx(0.0)

    def test_empty(self):
        assert z_score([], 1, 0.5, V, context_token_id=3) == (0.0, 0, 0)
        assert z_score([5], 1, 0.5, V, context_token_id=None) == (0.0, 0, 0)

    def test_return_types(self):
        z, n, g = z_score(_all_green_seq(2, 0.5, 5), 2, 0.5, V, context_token_id=7)
        assert isinstance(z, float) and isinstance(n, int) and isinstance(g, int)

    def test_detect_ids_wrapper(self):
        seq = _all_green_seq(2, 0.5, 30)
        r = detect_ids(seq, WatermarkConfig(key=2, gamma=0.5, vocab_size=V), context_token_id=7)
        assert r["num_scored"] == 30 and r["num_green"] == 30 and r["green_fraction"] == 1.0


# detector (statistical)
def _toy_generate(cfg: WatermarkConfig, T: int, seed: int, context: int = 7):
    """Sample T tokens from uniform logits passed through the KGW processor."""
    proc = KGWLogitsProcessor(cfg)
    gen = torch.Generator().manual_seed(seed)
    ids = torch.tensor([[context]])
    for _ in range(T):
        scores = proc(ids, torch.zeros(1, cfg.vocab_size))
        tok = torch.multinomial(torch.softmax(scores, -1), 1, generator=gen)
        ids = torch.cat([ids, tok], dim=1)
    return ids[0, 1:].tolist()


class TestDetectionStatistics:
    # same checks as check_watermark.py but on a toy uniform model

    def test_watermarked_detected(self):
        cfg = WatermarkConfig(key=3, gamma=0.5, delta=2.0, vocab_size=V)
        for seed in range(3):
            z = detect_ids(_toy_generate(cfg, 200, seed), cfg, context_token_id=7)["z"]
            assert z > 4, f"seed {seed}: z={z:.2f}"

    def test_delta_zero_not_detected(self):
        cfg = WatermarkConfig(key=3, gamma=0.5, delta=0.0, vocab_size=V)
        zs = [detect_ids(_toy_generate(cfg, 200, s), cfg, context_token_id=7)["z"] for s in range(20)]
        assert abs(np.mean(zs)) < 0.8 and max(abs(z) for z in zs) < 4

    def test_wrong_key_not_detected(self):
        gen_cfg = WatermarkConfig(key=3, gamma=0.5, delta=2.0, vocab_size=V)
        wrong = WatermarkConfig(key=4, gamma=0.5, delta=2.0, vocab_size=V)
        zs = [detect_ids(_toy_generate(gen_cfg, 200, s), wrong, context_token_id=7)["z"] for s in range(20)]
        assert abs(np.mean(zs)) < 0.8 and max(abs(z) for z in zs) < 4

    @pytest.mark.parametrize("gamma", [0.25, 0.5])
    def test_null_is_standard_normal(self, gamma):
        """Uniform random tokens (stand-in for human text): z should be ~N(0, 1)."""
        rng = np.random.default_rng(0)
        zs = [z_score(rng.integers(0, V, 300).tolist(), 5, gamma, V)[0] for _ in range(200)]
        assert abs(np.mean(zs)) < 0.25
        assert 0.75 < np.std(zs) < 1.25

    def test_z_grows_with_delta(self):
        means = []
        for delta in (0.5, 1.0, 2.0, 4.0):
            cfg = WatermarkConfig(key=3, gamma=0.5, delta=delta, vocab_size=V)
            means.append(np.mean([detect_ids(_toy_generate(cfg, 100, s), cfg, 7)["z"] for s in range(5)]))
        assert all(a < b for a, b in zip(means, means[1:])), means
