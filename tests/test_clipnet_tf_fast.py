"""The fast CLIPNET_TF DeepLIFT/SHAP and incremental ISM engines agree with
tangermeme's generic implementations (float64, random weights, CPU)."""

import pytest
import torch
from bpnetlite.bpnet import CountWrapper, ProfileWrapper, _ProfileLogitScaling
from tangermeme.deep_lift_shap import _nonlinear
from tangermeme.deep_lift_shap import deep_lift_shap as tm_deep_lift_shap
from tangermeme.saturation_mutagenesis import (
    saturation_mutagenesis as tm_saturation_mutagenesis,
)
from tangermeme.utils import random_one_hot

from personal_bpnet import CLIPNET_TF, TwoHotToOneHot
import personal_bpnet.clipnet_tf_fast as fast
from personal_bpnet.clipnet_tf_fast import deep_lift_shap, saturation_mutagenesis


def _model(counts_head_only=False, wrap=True, seed=0):
    torch.manual_seed(seed)
    m = CLIPNET_TF(counts_head_only=counts_head_only)
    for mod in m.modules():  # non-trivial eval-mode BatchNorm statistics
        if isinstance(mod, torch.nn.BatchNorm1d):
            n = mod.num_features
            mod.running_mean.uniform_(-0.5, 0.5)
            mod.running_var.uniform_(0.5, 2.0)
            mod.weight.data.uniform_(0.5, 1.5)
            mod.bias.data.uniform_(-0.2, 0.2 if n > 1 else 1.0)
    m = m.double().eval()
    return TwoHotToOneHot(m).eval() if wrap else m


def _X(n=2, seed=0):
    return random_one_hot((n, 4, 1000), random_state=seed).double()


def _rel(a, b):
    return float((a - b).norm() / b.norm())


try:  # tangermeme >= 1.5
    from tangermeme.deep_lift_shap import BilinearOp
except ImportError:
    BilinearOp = None


class _ProductProfileWrapper(torch.nn.Module):
    """bpnet-lite's ProfileWrapper with its logits * softmax(logits) written as
    a torch.nn.Softmax and a BilinearOp, as Cherimoya's ProfileWrapper is, so
    tangermeme applies its softmax and midpoint product rules."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.softmax = torch.nn.Softmax(dim=-1)
        self.product = BilinearOp("...,...->...")

    def forward(self, X):
        logits = self.model(X)[0]
        logits = logits - logits.mean(dim=-1, keepdim=True)
        return self.product(logits, self.softmax(logits)).sum(dim=-1, keepdim=True)


def _check(model, X, wrapper, ops, hypothetical, tol, **kwargs):
    expected = tm_deep_lift_shap(
        wrapper, X, n_shuffles=3, random_state=5, hypothetical=hypothetical,
        additional_nonlinear_ops=ops, device="cpu", warning_threshold=1e9,
    )
    got, deltas = deep_lift_shap(
        model, X, n_shuffles=3, random_state=5, hypothetical=hypothetical,
        return_deltas=True, device="cpu", **kwargs,
    )
    assert got.shape == X.shape
    assert _rel(got, expected) < tol
    assert float(deltas.max()) < tol


@pytest.mark.parametrize("hypothetical", [True, False])
def test_deep_lift_shap_counts_matches_tangermeme(hypothetical):
    model = _model()
    _check(model, _X(), CountWrapper(model), None, hypothetical, 1e-8)


@pytest.mark.skipif(BilinearOp is None, reason="needs tangermeme >= 1.5")
@pytest.mark.parametrize("hypothetical", [True, False])
def test_deep_lift_shap_profile_matches_tangermeme_product_rules(hypothetical):
    model = _model()
    _check(model, _X(), _ProductProfileWrapper(model), None, hypothetical, 1e-8,
           target="profile")


@pytest.mark.parametrize("hypothetical", [True, False])
def test_deep_lift_shap_profile_rescale_matches_bpnetlite_wrapper(hypothetical):
    # The elementwise rescale rule over the whole product is not exactly
    # conservative here (a logit whose change is tiny gets an unbounded secant),
    # so this legacy rule only agrees with tangermeme to ~1e-6.
    model = _model()
    _check(model, _X(), ProfileWrapper(model), {_ProfileLogitScaling: _nonlinear},
           hypothetical, 1e-4, target="profile", profile_rule="rescale")


def test_deep_lift_shap_counts_head_only_and_given_references():
    model, X = _model(counts_head_only=True), _X()
    refs = torch.stack([random_one_hot((3, 4, 1000), random_state=i) for i in range(2)]).double()
    expected = tm_deep_lift_shap(model, X, references=refs, device="cpu", warning_threshold=1e9)
    got = deep_lift_shap(model, X, references=refs, device="cpu", batch_size=1)
    assert _rel(got, expected) < 1e-8


def test_deep_lift_shap_unwrapped_twohot():
    """A bare CLIPNET_TF is attributed in its own (two-hot) encoding: the
    multipliers still sum to the change in the prediction."""

    model = _model(wrap=False)
    X = _X() * 2
    refs = torch.stack([random_one_hot((2, 4, 1000), random_state=i) for i in range(2)]).double() * 2
    _, deltas = deep_lift_shap(model, X, references=refs, return_deltas=True, device="cpu")
    assert float(deltas.max()) < 1e-8


def test_deep_lift_shap_rejects_bad_inputs():
    with pytest.raises(TypeError):
        deep_lift_shap(torch.nn.Linear(4, 1), _X(), device="cpu")
    with pytest.raises(ValueError):
        deep_lift_shap(_model(counts_head_only=True), _X(), target="profile", device="cpu")


def test_train_mode_model_is_attributed_in_eval_and_restored():
    model, X = _model(counts_head_only=True), _X(1)
    expected = deep_lift_shap(model, X, n_shuffles=2, random_state=0, device="cpu")
    model.train()
    got = deep_lift_shap(model, X, n_shuffles=2, random_state=0, device="cpu")
    assert model.training and model.model.training
    assert torch.equal(got, expected)


@pytest.mark.parametrize("batch_size", [30, 200])  # 1 and 3 sequences per step
@pytest.mark.parametrize("start,end", [(0, 24), (480, 520), (970, -1)])
def test_saturation_mutagenesis_matches_tangermeme(start, end, batch_size):
    model = _model()
    X = _X(3, seed=1)
    X[0, :, start + 3] = 0  # an N: all four substitutions are kept
    expected = tm_saturation_mutagenesis(
        model, X, start=start, end=end, raw_outputs=True, device="cpu"
    )
    got = saturation_mutagenesis(
        model, X, start=start, end=end, output="both", raw_outputs=True,
        batch_size=batch_size, device="cpu",
    )
    for g, e in zip(got[0], expected[0]):
        assert torch.allclose(g, e, rtol=0, atol=1e-10)
    for g, e in zip(got[1], expected[1]):
        assert g.shape == e.shape
        assert float((g - e).abs().max()) < 1e-10


def test_saturation_mutagenesis_profile_attributions_are_unreduced():
    """output="profile" keeps every profile position: tangermeme's centered
    deltas before its mean over the outputs (which `counts` still takes)."""

    model, X = _model(), _X(2, seed=3)
    y0, y_hat = saturation_mutagenesis(model, X, start=10, end=30, output="profile",
                                       raw_outputs=True, device="cpu")
    d = y_hat - y0[:, None, None]
    d = d - d.mean(dim=1, keepdim=True)
    hyp = saturation_mutagenesis(model, X, start=10, end=30, output="profile",
                                 hypothetical=True, device="cpu")
    obs = saturation_mutagenesis(model, X, start=10, end=30, output="profile",
                                 device="cpu")
    assert hyp.shape == (2, 4, 20, 1000)
    assert torch.allclose(hyp, d, rtol=0, atol=1e-12)
    assert torch.allclose(obs, X[:, :, 10:30, None] * d, rtol=0, atol=1e-12)
    expected = tm_saturation_mutagenesis(
        _ProfileHead(model), X, start=10, end=30, hypothetical=True, device="cpu"
    )
    assert float((hyp.mean(dim=-1) - expected).abs().max()) < 1e-10


@pytest.mark.parametrize("compile", [True, False])
def test_saturation_mutagenesis_fusion_modes_agree(compile):
    import personal_bpnet.clipnet_tf_fast as fast

    model, X = _model(), _X(1, seed=4)
    kwargs = dict(start=0, end=12, output="both", raw_outputs=True, device="cpu")
    got = saturation_mutagenesis(model, X, compile=compile, **kwargs)
    eager = fast._fused
    try:
        fast._fused = lambda fn, *args, **kw: fn
        expected = saturation_mutagenesis(model, X, **kwargs)
    finally:
        fast._fused = eager
    for g, e in zip(got[1], expected[1]):
        assert float((g - e).abs().max()) < 1e-12


class _ProfileHead(torch.nn.Module):
    """The profile head alone, for tangermeme."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, X):
        return self.model(X)[0]


def test_saturation_mutagenesis_attributions_match_tangermeme():
    model = _model(counts_head_only=True)
    X = _X(seed=2)
    for hypothetical in (True, False):
        expected = tm_saturation_mutagenesis(
            model, X, start=100, end=140, hypothetical=hypothetical, device="cpu"
        )
        got = saturation_mutagenesis(
            model, X, start=100, end=140, hypothetical=hypothetical, device="cpu"
        )
        assert float((got - expected).abs().max()) < 1e-10


@pytest.mark.parametrize("compile", [True, False])
def test_deep_lift_shap_fusion_modes_agree(compile):
    """torch.compile (Inductor; its C++ backend on the CPU, Triton on CUDA) and
    TorchScript fuse the same rules: both match the unfused rules."""

    import personal_bpnet.clipnet_tf_fast as fast

    model, X = _model(), _X(3)
    kwargs = dict(n_shuffles=2, random_state=1, device="cpu", batch_size=2,
                  hypothetical=True)
    got = deep_lift_shap(model, X, target="profile", compile=compile, **kwargs)
    eager = fast._fused
    try:
        fast._fused = lambda fn, *args, **kwargs: fn
        expected = deep_lift_shap(model, X, target="profile", **kwargs)
    finally:
        fast._fused = eager
    assert _rel(got, expected) < 1e-12


def test_resolve_compile():
    from personal_bpnet.clipnet_tf_fast import _resolve_compile

    cpu = torch.device("cpu")
    assert _resolve_compile(None, cpu) == "script"
    assert _resolve_compile(False, cpu) == "script"
    assert _resolve_compile(True, cpu) == "compile"


@pytest.mark.parametrize("tf32", [True, False])
def test_tf32_is_set_during_the_call_and_restored(tf32, monkeypatch):
    import personal_bpnet.clipnet_tf_fast as fast

    cudnn, matmul = torch.backends.cudnn, torch.backends.cuda.matmul
    before = (cudnn.allow_tf32, matmul.allow_tf32)
    seen = []
    real = fast._saturation_mutagenesis

    def spy(*args, **kwargs):
        seen.append((cudnn.allow_tf32, matmul.allow_tf32))
        return real(*args, **kwargs)

    monkeypatch.setattr(fast, "_saturation_mutagenesis", spy)
    try:
        cudnn.allow_tf32 = matmul.allow_tf32 = not tf32
        saturation_mutagenesis(_model(counts_head_only=True), _X(1), start=0, end=4,
                               device="cpu", tf32=tf32)
        assert seen == [(tf32, tf32)]
        assert (cudnn.allow_tf32, matmul.allow_tf32) == (not tf32, not tf32)
    finally:
        cudnn.allow_tf32, matmul.allow_tf32 = before


def test_tf32_restored_when_the_call_raises():
    cudnn = torch.backends.cudnn
    before = cudnn.allow_tf32
    try:
        cudnn.allow_tf32 = True
        with pytest.raises(ValueError):
            deep_lift_shap(_model(counts_head_only=True), _X(), target="profile",
                           device="cpu")
        assert cudnn.allow_tf32 is True
    finally:
        cudnn.allow_tf32 = before


# ----------------------------------------------------------------------- PISA


class _Reciprocal(torch.nn.Module):
    def forward(self, x):
        return x.reciprocal()


class _PisaOutputs(torch.nn.Module):
    """What tangermeme's pisa attributes for each target, at outputs idx: the
    profile head's output, or the track c * y / (sum(y) + 1e-3) written with
    BilinearOp products and a reciprocal registered with the rescale rule."""

    def __init__(self, model, idx, target):
        super().__init__()
        self.model, self.idx, self.target = model, idx, target
        self.reciprocal = _Reciprocal()
        self.scale = BilinearOp("...,...->...")
        self.product = BilinearOp("...,...->...")

    def forward(self, X):
        y, c = self.model(X)
        if self.target == "track":
            w = self.scale(c, self.reciprocal(y.sum(-1, keepdim=True) + 1e-3))
            y = self.product(y, w.expand_as(y))
        return y[:, self.idx]


@pytest.mark.skipif(BilinearOp is None, reason="needs tangermeme >= 1.5")
@pytest.mark.parametrize("target", ["track", "profile"])
@pytest.mark.parametrize("hypothetical", [True, False])
def test_pisa_matches_tangermeme(target, hypothetical):
    from tangermeme.pisa import pisa as tm_pisa

    from personal_bpnet.clipnet_tf_fast import pisa

    model, X = _model(), _X(2)
    idx = torch.arange(480, 520)  # across the strands' boundary
    expected = tm_pisa(
        _PisaOutputs(model, idx, target), X, n_shuffles=2, random_state=3,
        batch_size=40, hypothetical=hypothetical, device="cpu", warning_threshold=1e9,
        additional_nonlinear_ops={_Reciprocal: _nonlinear},
    )
    got, deltas = pisa(model, X, target=target, outputs=idx, n_shuffles=2,
                       random_state=3, hypothetical=hypothetical, return_deltas=True,
                       device="cpu", batch_size=16)  # does not divide 40 evenly
    assert got.shape == (2, 40, 4, 1000)
    assert _rel(got, expected) < 1e-10
    assert deltas.shape == (2, 2, 40)
    assert float(deltas.max()) < 1e-10


def test_pisa_channels_select_the_strands():
    from personal_bpnet.clipnet_tf_fast import pisa

    model, X = _model(), _X(1)
    kwargs = dict(n_shuffles=1, random_state=0, hypothetical=True, device="cpu")
    both = pisa(model, X, **kwargs)
    assert both.shape == (1, 1000, 4, 1000)
    for channel in (0, 1):
        got = pisa(model, X, channel=channel, **kwargs)
        assert torch.allclose(got, both[:, 500 * channel : 500 * (channel + 1)],
                              rtol=0, atol=1e-12)


def test_pisa_given_references_and_fusion_modes():
    import personal_bpnet.clipnet_tf_fast as fast

    model, X = _model(), _X(1)
    refs = random_one_hot((2, 4, 1000), random_state=0).double()[None]
    kwargs = dict(outputs=range(0, 1000, 50), references=refs, hypothetical=True,
                  device="cpu")
    got = fast.pisa(model, X, compile=True, **kwargs)
    script = fast.pisa(model, X, compile=False, **kwargs)
    eager = fast._fused
    try:
        fast._fused = lambda fn, *args, **kw: fn
        expected = fast.pisa(model, X, **kwargs)
    finally:
        fast._fused = eager
    assert _rel(got, expected) < 1e-12 and _rel(script, expected) < 1e-12


def test_pisa_rejects_bad_inputs():
    from personal_bpnet.clipnet_tf_fast import pisa

    with pytest.raises(ValueError):
        pisa(_model(counts_head_only=True), _X(1), device="cpu")
    with pytest.raises(ValueError):
        pisa(_model(), _X(1), channel=2, device="cpu")
    with pytest.raises(ValueError):
        pisa(_model(), _X(1), target="counts", device="cpu")
    with pytest.raises(ValueError):
        pisa(_model(), _X(1), outputs=[1000], device="cpu")


class _Log(torch.nn.Module):
    def forward(self, x):
        return x.log()


class _Exp(torch.nn.Module):
    def forward(self, x):
        return x.exp()


class _ShapeWrapper(torch.nn.Module):
    """sum_j w_j p_j, p = y / (sum(y) + 1e-3), w fixed: the "shape" target,
    written in log space, exp(log(w . y) - log(sum(y) + 1e-3)), with the
    rescale rule at each log and at the exp."""

    def __init__(self, model, w):
        super().__init__()
        self.model, self.w = model, w
        self.log_u, self.log_t, self.exp = _Log(), _Log(), _Exp()

    def forward(self, X):
        y = self.model(X)[0]
        u = (y * self.w).sum(-1, keepdim=True)
        return self.exp(self.log_u(u) - self.log_t(y.sum(-1, keepdim=True) + 1e-3))


@pytest.mark.skipif(BilinearOp is None, reason="needs tangermeme >= 1.5")
@pytest.mark.parametrize("hypothetical", [True, False])
def test_deep_lift_shap_shape_matches_tangermeme(hypothetical):
    model, X = _model(), _X(2)
    refs = torch.stack([random_one_hot((3, 4, 1000), random_state=i) for i in range(2)]).double()
    model.eval()
    with torch.no_grad():  # the weights are each sequence's own p
        y = model(X)[0]
    W = y / (y.sum(-1, keepdim=True) + 1e-3)
    expected = []
    for i in range(len(X)):
        expected.append(tm_deep_lift_shap(
            _ShapeWrapper(model, W[i : i + 1]), X[i : i + 1], references=refs[i : i + 1],
            hypothetical=hypothetical, device="cpu", warning_threshold=1e9,
            additional_nonlinear_ops={_Log: _nonlinear, _Exp: _nonlinear},
        ))
    got, deltas = deep_lift_shap(model, X, target="shape", references=refs,
                                 hypothetical=hypothetical, return_deltas=True,
                                 device="cpu")
    assert _rel(got, torch.cat(expected)) < 1e-10
    assert float(deltas.max()) < 1e-10


def _shape_inputs(seed=0, S=3, K=4, n=50):
    g = torch.Generator().manual_seed(seed)
    yx = torch.rand(S, 1, n, generator=g, dtype=torch.float64) * 5
    yr = torch.rand(S, K, n, generator=g, dtype=torch.float64) * 5
    return yx, yr


@pytest.mark.parametrize("zeros", ["none", "some references", "sparse references"])
def test_shape_rule_is_conservative(zeros):
    """The multipliers sum to T_x - T_r for every pair, including references
    with no signal (u_r = 0) and references with signal only where the
    sequence has none (also u_r = 0)."""
    yx, yr = _shape_inputs()
    if zeros == "some references":
        yr[:, :2] = 0
    elif zeros == "sparse references":
        yx[..., :25] = 0
        yr[..., 25:] = 0
    Tx, Tr, g = fast._shape_rule(yx, yr)
    assert torch.isfinite(g).all()
    assert torch.allclose((g * (yx - yr)).sum(-1), Tx - Tr, rtol=0, atol=1e-12)
    if zeros != "none":
        assert (Tr[:, :2] == 0).all() if zeros == "some references" else (Tr == 0).all()


def test_shape_rule_stays_bounded_for_references_without_signal():
    """A reference that predicts (almost) nothing makes 1 / t_r ~ 1000. The
    midpoint product rule's multipliers carried (1 / t_x + 1 / t_r) / 2, ~500
    where 1 / t_x is ~0.01-0.3; the log-space rule's stay at the scale of
    w / t_x."""
    yx, yr = _shape_inputs(S=1, K=3)
    yr[0, 0] = 0
    yr[0, 1] = 1e-7
    yr[0, 2] = 1e-3
    Tx, Tr, g = fast._shape_rule(yx, yr)
    tx = yx.sum(-1) + 1e-3
    scale = float((yx / tx[..., None]).max() / tx.max())
    assert float(g.abs().max()) < 20 * scale
    assert torch.allclose((g * (yx - yr)).sum(-1), Tx - Tr, rtol=0, atol=1e-12)


def test_shape_rule_float32_matches_float64():
    yx, yr = _shape_inputs(seed=1)
    yr[:, 0] = 0
    yr[:, 1] = 1e-6
    g64 = fast._shape_rule(yx, yr)[2]
    g32 = fast._shape_rule(yx.float(), yr.float())[2].double()
    assert _rel(g32, g64) < 1e-5


# ----------------------------------------------------------------------- DFIM


def _observed(a, x):
    return (a * x).sum(-2)


@pytest.mark.skipif(BilinearOp is None, reason="needs tangermeme >= 1.5")
@pytest.mark.parametrize("target", ["counts", "profile", "shape"])
def test_dfim_matches_tangermeme_per_substitution(target):
    """Each FIS row is C_x - C_x' for one substitution, with both attributed
    by tangermeme against the sequence's references."""

    from personal_bpnet.clipnet_tf_fast import dfim

    model, X = _model(), _X(2, seed=4)
    refs = torch.stack([random_one_hot((3, 4, 1000), random_state=i) for i in range(2)]).double()
    start, end = 100, 104

    def wrapper(z):
        if target == "counts":
            return CountWrapper(model), None
        if target == "profile":
            return _ProductProfileWrapper(model), None
        model.eval()  # tangermeme leaves the model in train mode
        with torch.no_grad():
            y = model(z)[0]
        wrapper = _ShapeWrapper(model, y / (y.sum(-1, keepdim=True) + 1e-3))
        return wrapper, {_Log: _nonlinear, _Exp: _nonlinear}

    def attr(z, R):
        w, ops = wrapper(z)
        return _observed(tm_deep_lift_shap(w, z, references=R, device="cpu",
                                           warning_threshold=1e9,
                                           additional_nonlinear_ops=ops), z)[0]

    got, deltas = dfim(model, X, start, end, target=target, references=refs, reduce=None,
                       return_deltas=True, device="cpu", batch_size=5)  # 5 doesn't divide 13
    assert got.shape == (2, end - start, 4, 1000)
    for n in range(2):
        x, R = X[n : n + 1], refs[n : n + 1]
        c0 = attr(x, R)
        for i, s in enumerate(range(start, end)):
            for b in range(4):
                if X[n, b, s] == 1:
                    assert torch.equal(got[n, i, b], torch.zeros(1000, dtype=got.dtype))
                    continue
                xm = x.clone()
                xm[0, :, s] = 0
                xm[0, b, s] = 1
                assert _rel(got[n, i, b], c0 - attr(xm, R)) < 1e-10
    assert all(d.shape == (1 + 3 * (end - start), 3) for d in deltas)
    assert max(float(d.max()) for d in deltas) < 1e-10


def test_dfim_extrema_and_n_positions():
    from personal_bpnet.clipnet_tf_fast import dfim

    model, X = _model(counts_head_only=True), _X(2, seed=5)
    X[1, :, 52] = 0  # an N: all four bases are substitutions
    # (tangermeme's shuffles refuse an N, so the references are given)
    refs = torch.stack([random_one_hot((2, 4, 1000), random_state=i) for i in range(2)]).double()
    kwargs = dict(start=50, end=55, references=refs, device="cpu")
    full, deltas = dfim(model, X, reduce=None, return_deltas=True, **kwargs)
    ext = dfim(model, X, **kwargs)
    assert [len(d) for d in deltas] == [1 + 15, 1 + 16]
    subst = ~X[:, :, 50:55].bool().permute(0, 2, 1)[..., None]
    hi = torch.where(subst, full, -torch.inf).amax(2)
    lo = torch.where(subst, full, torch.inf).amin(2)
    assert ext.shape == (2, 5, 1000)
    assert torch.equal(ext, torch.where(-lo > hi, lo, hi))


def test_dfim_shuffle_matches_tangermeme():
    from personal_bpnet.clipnet_tf_fast import _window_variants, dfim_shuffle

    model, X = _model(), _X(2, seed=6)
    refs = torch.stack([random_one_hot((2, 4, 1000), random_state=i) for i in range(2)]).double()
    got = dfim_shuffle(model, X, 480, 520, n=3, references=refs, random_state=0, reduce=None,
                       device="cpu", batch_size=2)
    mean = dfim_shuffle(model, X, 480, 520, n=3, references=refs, random_state=0, device="cpu")
    assert got.shape == (2, 3, 1000) and torch.allclose(mean, got.mean(1))
    for n in range(2):
        V = _window_variants(X[n], 480, 520, 3, "sequence", 0)
        assert torch.equal(V[..., :480], X[n, :, :480].expand(3, -1, -1))
        assert torch.equal(V[..., 520:], X[n, :, 520:].expand(3, -1, -1))
        c0 = _observed(tm_deep_lift_shap(CountWrapper(model), X[n : n + 1],
                                         references=refs[n : n + 1], device="cpu",
                                         warning_threshold=1e9), X[n : n + 1])
        for i in range(3):
            c1 = _observed(tm_deep_lift_shap(CountWrapper(model), V[i : i + 1],
                                             references=refs[n : n + 1], device="cpu",
                                             warning_threshold=1e9), V[i : i + 1])
            assert _rel(got[n, i], (c0 - c1)[0]) < 1e-10


def test_window_variants_window_mode_keeps_composition():
    from personal_bpnet.clipnet_tf_fast import _window_variants

    x = _X(1, seed=7)[0]
    V = _window_variants(x, 300, 340, 4, "window", 1)
    assert torch.equal(V[..., 300:340].sum(-1), x[:, 300:340].sum(-1).expand(4, -1))
    with pytest.raises(ValueError):
        _window_variants(x, 300, 340, 4, "motif", 1)
