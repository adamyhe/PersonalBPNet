# clipnet_tensorflow.py
# Author: Adam He <adamyhe@gmail.com>

"""
A class for importing CLIPNET models trained in TensorFlow into PyTorch.
"""

import os
import re

import torch

DEFAULT_HF_REPO = "adamyhe/clipnet"
DEFAULT_N_FOLDS = 9
DEFAULT_FOLD_PATTERN = "fold_{i}.h5"

_HF_REPO_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
_LOCAL_WEIGHT_SUFFIXES = (".h5", ".hdf5", ".torch", ".pt", ".pth")


def is_hf_source(source):
    """Return True if `source` looks like a Hugging Face repo ID or `hf://` URI.

    Existing local paths (files or directories) always return False. Paths that
    start with `.`, `/`, or `~`, contain backslashes, or end with a weight-file
    extension (e.g. `.h5`, `.torch`) also return False so typos in local paths
    raise FileNotFoundError instead of querying the Hub.
    """
    if not isinstance(source, str):
        return False
    if source.startswith("hf://"):
        return True
    if os.path.exists(source):
        return False
    if "\\" in source:
        return False
    if "@" in source:
        base, rev = source.split("@", 1)
        if not rev:
            return False
    else:
        base = source
    if base.startswith((".", "/", "~")):
        return False
    if base.lower().endswith(_LOCAL_WEIGHT_SUFFIXES):
        return False
    return bool(_HF_REPO_RE.match(base))


def _parse_hf_spec(spec):
    """Parse a Hugging Face repo ID or `hf://` URI into `(repo_id, filename, revision)`.

    Accepted forms:
      - `owner/repo` or `owner/repo@rev`
      - `hf://owner/repo` or `hf://owner/repo@rev`
      - `hf://owner/repo/path/to/file.h5` or `hf://owner/repo@rev/path/to/file.h5`
    """
    raw = spec[len("hf://") :] if spec.startswith("hf://") else spec
    raw = raw.strip("/")
    parts = raw.split("/")
    if len(parts) < 2 or not parts[0] or not parts[1]:
        raise ValueError(
            f"Invalid Hugging Face model identifier {spec!r}. "
            "Expected 'owner/repo', 'hf://owner/repo', or 'hf://owner/repo/filename'."
        )
    owner, repo_part = parts[0], parts[1]
    revision = None
    if "@" in repo_part:
        repo_name, revision = repo_part.split("@", 1)
        if not repo_name or not revision:
            raise ValueError(f"Invalid Hugging Face model identifier {spec!r}.")
    else:
        repo_name = repo_part
    repo_id = f"{owner}/{repo_name}"
    filename = "/".join(parts[2:]) or None
    return repo_id, filename, revision


def _merge_revision(explicit_revision, parsed_revision):
    if (
        explicit_revision is not None
        and parsed_revision is not None
        and explicit_revision != parsed_revision
    ):
        raise ValueError(
            f"Conflicting revisions: {explicit_revision!r} vs {parsed_revision!r}."
        )
    return explicit_revision if explicit_revision is not None else parsed_revision


def _download_hf_file(
    repo_id,
    filename,
    *,
    revision=None,
    cache_dir=None,
    token=None,
    local_files_only=False,
):
    """Download and cache a single file from Hugging Face Hub."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as e:
        raise ImportError(
            "Downloading CLIPNET_TF weights from Hugging Face requires "
            "`huggingface-hub`. Install it with `pip install 'personalbpnet[tf]'` "
            "(or `uv add 'personalbpnet[tf]'`)."
        ) from e

    return hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        revision=revision,
        cache_dir=cache_dir,
        token=token,
        local_files_only=local_files_only,
    )


def resolve_pretrained_paths(
    source=DEFAULT_HF_REPO,
    *,
    folds=None,
    pattern=DEFAULT_FOLD_PATTERN,
    revision=None,
    cache_dir=None,
    token=None,
    local_files_only=False,
):
    """Resolve a local path or Hugging Face repo/URI to a list of local `.h5` paths.

    - If `source` is a Hugging Face repo (`owner/repo` or `hf://owner/repo`),
      downloads and caches `pattern.format(i=i)` for each fold in `folds`
      (default 1..9).
    - If `source` is a Hugging Face file URI (`hf://owner/repo/fold_1.h5`),
      downloads and caches that single file (requires `folds=None`).
    - If `source` is an existing local directory, expands it to
      `pattern.format(i=i)` for each fold in `folds` (default 1..9).
    - Otherwise returns `[os.fspath(source)]` unchanged.
    """
    fold_list = (
        list(range(1, DEFAULT_N_FOLDS + 1)) if folds is None else list(folds)
    )
    if is_hf_source(source):
        repo_id, filename, parsed_rev = _parse_hf_spec(source)
        rev = _merge_revision(revision, parsed_rev)
        if filename is not None:
            if folds is not None:
                raise ValueError(
                    f"Cannot specify `folds` when source {source!r} points to a single file."
                )
            return [
                _download_hf_file(
                    repo_id,
                    filename,
                    revision=rev,
                    cache_dir=cache_dir,
                    token=token,
                    local_files_only=local_files_only,
                )
            ]
        return [
            _download_hf_file(
                repo_id,
                pattern.format(i=i),
                revision=rev,
                cache_dir=cache_dir,
                token=token,
                local_files_only=local_files_only,
            )
            for i in fold_list
        ]

    path = os.fspath(source)
    if os.path.isdir(path):
        return [os.path.join(path, pattern.format(i=i)) for i in fold_list]
    return [path]


def _namer(prefix, suffix):
    """
    A small helper function to make fetching names from h5 files easier.
    """
    return f"{prefix}{suffix}/{prefix}{suffix}"


def _convert_w(x):
    """
    A small helper function to make loading weight parameters easier.
    """
    return torch.nn.Parameter(torch.tensor(x[:]).permute(2, 1, 0))


def _convert_b(x):
    """
    A small helper function to make loading bias parameters easier.
    """
    return torch.nn.Parameter(torch.tensor(x[:]))


def _get_tf_same_padding(kernel_size, dilation=1):
    """
    Returns the left and right padding for a given kernel size and dilation.
    Necessary to reproduce TensorFlow's "same" padding in PyTorch.
    """
    total_pad = (kernel_size - 1) * dilation
    pad_left = total_pad // 2
    pad_right = total_pad - pad_left
    return pad_left, pad_right


class AsymmetricPad(torch.nn.Module):
    """
    This layer manually injects asymmetric padding into a convolutional layer.
    Set the padding on the convolutional layer to 0 and use this layer to
    inject asymmetric padding. This reproduces TensorFlow's "same" padding in PyTorch.
    """

    def __init__(self, kernel_size, dilation=1):
        super(AsymmetricPad, self).__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation

    def forward(self, x):
        pad_left, pad_right = _get_tf_same_padding(self.kernel_size, self.dilation)
        pad_layer = torch.nn.ConstantPad1d((pad_left, pad_right), 0)
        return pad_layer(x)


class TwoHotToOneHot(torch.nn.Module):
    """
    A small wrapper to allow models trained on TwoHot data to be used on OneHot data.
    """

    def __init__(self, model):
        super(TwoHotToOneHot, self).__init__()
        self.model = model

    def forward(self, X, X_ctl=None):
        return self.model(X * 2, X_ctl)


class CLIPNET_TF(torch.nn.Module):
    """
    This is a reference implementation for CLIPNET models. It exactly matches the
    architecture in the main CLIPNET TensorFlow repository and contains a method
    for converting the TensorFlow weights to PyTorch. Note that this architecture
    differs from the one found in clipnet_pytorch.py, which is a complete rewrite
    in PyTorch and takes a lot more cues from ProCapNet/BPNet.

    Parameters
    ----------
    counts_head_only : bool
            If True, create a model with only the counts head.
            Set to load "PauseNet" models, which only predict a single scalar.
    """

    def __init__(self, counts_head_only=False):
        super(CLIPNET_TF, self).__init__()
        self.n_layers = 9
        self.counts_head_only = counts_head_only

        self.input = torch.nn.Identity()
        self.ibnorm = torch.nn.BatchNorm1d(4)
        self.iconv = torch.nn.Conv1d(4, 64, kernel_size=8, padding=0)
        self.ibn = torch.nn.BatchNorm1d(64)
        self.irelu = torch.nn.ELU(alpha=1)
        self.imp = torch.nn.MaxPool1d(2)

        self.sconv = torch.nn.Conv1d(64, 64, kernel_size=4, padding=0)
        self.sbnorm = torch.nn.BatchNorm1d(64)
        self.srelu = torch.nn.ReLU()
        self.smp = torch.nn.MaxPool1d(2)

        self.rconv = torch.nn.Conv1d(64, 64, kernel_size=1, padding=0)
        self.rpads = torch.nn.ModuleList(
            [AsymmetricPad(kernel_size=3, dilation=2**i) for i in range(self.n_layers)]
        )
        self.rconvs = torch.nn.ModuleList(
            [
                torch.nn.Conv1d(64, 64, kernel_size=3, padding=0, dilation=2**i)
                for i in range(self.n_layers)
            ]
        )
        self.rbnorms = torch.nn.ModuleList(
            [torch.nn.BatchNorm1d(64) for i in range(self.n_layers)]
        )
        self.rrelus = torch.nn.ModuleList(
            [torch.nn.ReLU() for i in range(self.n_layers)]
        )
        self.skipbnorms = torch.nn.ModuleList(
            [torch.nn.BatchNorm1d(64) for i in range(self.n_layers)]
        )
        self.skiprelus = torch.nn.ModuleList(
            [torch.nn.ReLU() for i in range(self.n_layers)]
        )
        self.skipmp = torch.nn.MaxPool1d(2)

        if not self.counts_head_only:
            self.plinear = torch.nn.Linear(7872, 1000)
            self.pbnorm = torch.nn.BatchNorm1d(1000)
            self.prelu = torch.nn.ReLU()

        self.cavgpool = torch.nn.AdaptiveAvgPool1d(1)
        self.clinear = torch.nn.Linear(64, 1)
        self.cbnorm = torch.nn.BatchNorm1d(1)
        self.crelu = torch.nn.ReLU()

    def forward(self, X, X_ctl=None):
        """
        A forward pass of the model.

        This method takes in a nucleotide sequence X and makes predictions
        for the profile and for the counts.

        Parameters
        ----------
        X: torch.tensor, shape=(batch_size, 4, length)
                The two-hot encoded batch of sequences.
        X_ctl: None
                Should be None for compatibility with BPNet wrappers.

        Returns
        -------
        y_profile: torch.tensor, shape=(batch_size, out_length * n_strands)
                The output predictions for each strand.
        y_counts: torch.tensor, shape=(batch_size, 1)
                The output predictions for the counts (in RPM scale).
        """
        # input
        X = self.input(X)
        X = self.ibnorm(X)
        # Apply first convolutional layer
        X = self.iconv(X)
        X = self.ibn(X)
        X = self.irelu(X)
        X = self.imp(X)
        # Apply second convolutional layer
        X = self.sconv(X)
        X = self.sbnorm(X)
        X = self.srelu(X)
        X = self.smp(X)
        # Apply third convolutional layer (for shape compatibility)
        X = self.rconv(X)
        # Apply dilated residual layers
        for i in range(self.n_layers):
            # Dilated convolution
            X_conv = self.rpads[i](X)
            X_conv = self.rconvs[i](X_conv)
            X_conv = self.rbnorms[i](X_conv)
            X_conv = self.rrelus[i](X_conv)
            # Skip connection
            X = torch.add(X, X_conv)
            X = self.skipbnorms[i](X)
            X = self.skiprelus[i](X)
        # Max pooling after residual layers
        X = self.skipmp(X)
        # Count prediction
        y_counts = self.cavgpool(X).squeeze(-1)
        y_counts = self.clinear(y_counts)
        y_counts = self.cbnorm(y_counts)
        y_counts = self.crelu(y_counts)
        if self.counts_head_only:
            return y_counts
        else:
            # Profile prediction
            # We need to manually permute and flatten since the pytorch
            # conv layers output a tensor of shape (batch, channels, steps), but
            # the linear weights expect a tensor of shape (batch, steps, channels)
            y_profile = X.permute(0, 2, 1).reshape(X.shape[0], -1)
            y_profile = self.plinear(y_profile)
            y_profile = self.pbnorm(y_profile)
            y_profile = self.prelu(y_profile)
            return y_profile, y_counts

    @classmethod
    def from_tf(cls, filename, counts_head_only=False):
        """Loads a model from the CLIPNET TensorFlow format.

        Note that this method does not require the installation of TensorFlow and
        differs in architecture from the PyTorch implementation in this repository.
        Notably, CLIPNET_TF models take in 1000 bp sequence inputs and yield 500 bp
        predictions.

        See https://github.com/Danko-Lab/clipnet for more details.

        Parameters
        ----------
        filename: str or os.PathLike
                The path to the `.h5` file storing the trained model parameters,
                or a Hugging Face file URI such as
                `'hf://adamyhe/clipnet/fold_1.h5'`.
        counts_head_only: bool
                Use this flag to load a model with only the counts head. This is mostly
                used for "PauseNet" models, which trim the profile head and fine-tune
                the counts head.

        Returns
        -------
        model: CLIPNET_TF
                A CLIPNET tensorflow model compatible with this repository in PyTorch.
        """
        import h5py

        if isinstance(filename, str) and filename.startswith("hf://"):
            repo_id, hf_filename, rev = _parse_hf_spec(filename)
            if hf_filename is None:
                raise ValueError(
                    f"Expected a file path inside {filename!r} "
                    f"(e.g. 'hf://{repo_id}/fold_1.h5'), or use "
                    "CLIPNET_TF.from_pretrained()."
                )
            filename = _download_hf_file(repo_id, hf_filename, revision=rev)

        k, b, mm, mv = "kernel:0", "bias:0", "moving_mean:0", "moving_variance:0"
        model = cls(counts_head_only=counts_head_only)

        with h5py.File(filename, "r") as h5:
            w = h5["model_weights"]

            ibnorm = _namer("batch_normalization", "")
            model.ibnorm.weight.data = _convert_b(w[ibnorm]["gamma:0"])
            model.ibnorm.bias.data = _convert_b(w[ibnorm]["beta:0"])
            model.ibnorm.running_mean = _convert_b(w[ibnorm][mm])
            model.ibnorm.running_var = _convert_b(w[ibnorm][mv])
            model.ibnorm.running_mean.requires_grad = False
            model.ibnorm.running_var.requires_grad = False
            model.ibnorm.eps = 0.001
            model.ibnorm.momentum = 0.99

            iconv = _namer("conv1d", "")
            model.iconv.weight.data = _convert_w(w[iconv][k])
            model.iconv.bias.data = _convert_b(w[iconv][b])

            ibn = _namer("batch_normalization", "_1")
            model.ibn.weight.data = _convert_b(w[ibn]["gamma:0"])
            model.ibn.bias.data = _convert_b(w[ibn]["beta:0"])
            model.ibn.running_mean = _convert_b(w[ibn][mm])
            model.ibn.running_var = _convert_b(w[ibn][mv])
            model.ibn.running_mean.requires_grad = False
            model.ibn.running_var.requires_grad = False
            model.ibn.eps = 0.001
            model.ibn.momentum = 0.99

            sconv = _namer("conv1d", "_1")
            model.sconv.weight.data = _convert_w(w[sconv][k])
            model.sconv.bias.data = _convert_b(w[sconv][b])

            sbn = _namer("batch_normalization", "_2")
            model.sbnorm.weight.data = _convert_b(w[sbn]["gamma:0"])
            model.sbnorm.bias.data = _convert_b(w[sbn]["beta:0"])
            model.sbnorm.running_mean = _convert_b(w[sbn][mm])
            model.sbnorm.running_var = _convert_b(w[sbn][mv])
            model.sbnorm.running_mean.requires_grad = False
            model.sbnorm.running_var.requires_grad = False
            model.sbnorm.eps = 0.001
            model.sbnorm.momentum = 0.99

            rconv = _namer("conv1d", "_2")
            model.rconv.weight.data = _convert_w(w[rconv][k])
            model.rconv.bias.data = _convert_b(w[rconv][b])

            for i in range(1, 9 + 1):
                rconv = _namer("conv1d", f"_{i + 2}")
                model.rconvs[i - 1].weight.data = _convert_w(w[rconv][k])
                model.rconvs[i - 1].bias.data = _convert_b(w[rconv][b])

                rbn = _namer("batch_normalization", f"_{(2 * i - 1) + 2}")
                model.rbnorms[i - 1].weight.data = _convert_b(w[rbn]["gamma:0"])
                model.rbnorms[i - 1].bias.data = _convert_b(w[rbn]["beta:0"])
                model.rbnorms[i - 1].running_mean = _convert_b(w[rbn][mm])
                model.rbnorms[i - 1].running_var = _convert_b(w[rbn][mv])
                model.rbnorms[i - 1].running_mean.requires_grad = False
                model.rbnorms[i - 1].running_var.requires_grad = False
                model.rbnorms[i - 1].eps = 0.001
                model.rbnorms[i - 1].momentum = 0.99

                skipbn = _namer("batch_normalization", f"_{(2 * i - 1) + 3}")
                model.skipbnorms[i - 1].weight.data = _convert_b(w[skipbn]["gamma:0"])
                model.skipbnorms[i - 1].bias.data = _convert_b(w[skipbn]["beta:0"])
                model.skipbnorms[i - 1].running_mean = _convert_b(w[skipbn][mm])
                model.skipbnorms[i - 1].running_var = _convert_b(w[skipbn][mv])
                model.skipbnorms[i - 1].running_mean.requires_grad = False
                model.skipbnorms[i - 1].running_var.requires_grad = False
                model.skipbnorms[i - 1].eps = 0.001
                model.skipbnorms[i - 1].momentum = 0.99

            if counts_head_only:
                clinear = _namer("new_dense", "")
                model.clinear.weight.data = torch.nn.Parameter(
                    torch.tensor(w[clinear][k][:].T)
                )
                model.clinear.bias.data = _convert_b(w[clinear][b])

                cbn = _namer("new_batch_normalization", "")
                model.cbnorm.weight.data = _convert_b(w[cbn]["gamma:0"])
                model.cbnorm.bias.data = _convert_b(w[cbn]["beta:0"])
                model.cbnorm.running_mean = _convert_b(w[cbn][mm])
                model.cbnorm.running_var = _convert_b(w[cbn][mv])
                model.cbnorm.running_mean.requires_grad = False
                model.cbnorm.running_var.requires_grad = False
                model.cbnorm.eps = 0.001
                model.cbnorm.momentum = 0.99

            else:
                plinear = _namer("dense", "")
                model.plinear.weight.data = torch.nn.Parameter(
                    torch.tensor(w[plinear][k][:].T)
                )
                model.plinear.bias.data = _convert_b(w[plinear][b])

                pbn = _namer("batch_normalization", "_21")
                model.pbnorm.weight.data = _convert_b(w[pbn]["gamma:0"])
                model.pbnorm.bias.data = _convert_b(w[pbn]["beta:0"])
                model.pbnorm.running_mean = _convert_b(w[pbn][mm])
                model.pbnorm.running_var = _convert_b(w[pbn][mv])
                model.pbnorm.running_mean.requires_grad = False
                model.pbnorm.running_var.requires_grad = False
                model.pbnorm.eps = 0.001
                model.pbnorm.momentum = 0.99

                clinear = _namer("dense", "_1")
                model.clinear.weight.data = torch.nn.Parameter(
                    torch.tensor(w[clinear][k][:].T)
                )
                model.clinear.bias.data = _convert_b(w[clinear][b])

                cbn = _namer("batch_normalization", "_22")
                model.cbnorm.weight.data = _convert_b(w[cbn]["gamma:0"])
                model.cbnorm.bias.data = _convert_b(w[cbn]["beta:0"])
                model.cbnorm.running_mean = _convert_b(w[cbn][mm])
                model.cbnorm.running_var = _convert_b(w[cbn][mv])
                model.cbnorm.running_mean.requires_grad = False
                model.cbnorm.running_var.requires_grad = False
                model.cbnorm.eps = 0.001
                model.cbnorm.momentum = 0.99

        return model

    @classmethod
    def from_pretrained(
        cls,
        repo_id=DEFAULT_HF_REPO,
        fold=1,
        *,
        filename=None,
        revision=None,
        cache_dir=None,
        token=None,
        local_files_only=False,
        counts_head_only=False,
    ):
        """Download (if needed) and load a single pretrained `CLIPNET_TF` fold.

        Weights are fetched from the Hugging Face Hub (default:
        `adamyhe/clipnet`) and cached locally via `huggingface_hub`. Local
        `.h5` files and local directories containing `fold_{i}.h5` are also
        accepted.

        Parameters
        ----------
        repo_id: str or os.PathLike
                Hugging Face repo ID (`'adamyhe/clipnet'`, optionally with
                `@revision`), `hf://` URI (`'hf://adamyhe/clipnet/fold_1.h5'`),
                or local path to a `.h5` file or directory. Defaults to
                `'adamyhe/clipnet'`.
        fold: int
                Fold index to load (1..9 for `adamyhe/clipnet`) when neither
                `filename` nor a file-specific `hf://` URI is given. Defaults
                to 1.
        filename: str, optional
                Explicit filename inside `repo_id` (overrides `fold`).
        revision: str, optional
                Hugging Face branch, tag, or commit hash.
        cache_dir: str or os.PathLike, optional
                Override the local Hugging Face cache directory.
        token: str or bool, optional
                Hugging Face authentication token (for private/gated repos).
        local_files_only: bool
                If True, only load from local cache without contacting the Hub.
        counts_head_only: bool
                Passed through to `from_tf()`.

        Returns
        -------
        model: CLIPNET_TF
        """
        if not is_hf_source(repo_id):
            path = os.fspath(repo_id)
            if os.path.isdir(path):
                target = (
                    filename
                    if filename is not None
                    else DEFAULT_FOLD_PATTERN.format(i=fold)
                )
                path = os.path.join(path, target)
            return cls.from_tf(path, counts_head_only=counts_head_only)

        parsed_repo, parsed_filename, parsed_rev = _parse_hf_spec(repo_id)
        rev = _merge_revision(revision, parsed_rev)
        if (
            filename is not None
            and parsed_filename is not None
            and filename != parsed_filename
        ):
            raise ValueError(
                f"Conflicting filenames: {filename!r} vs {parsed_filename!r}."
            )
        target_file = (
            filename or parsed_filename or DEFAULT_FOLD_PATTERN.format(i=fold)
        )
        local_path = _download_hf_file(
            parsed_repo,
            target_file,
            revision=rev,
            cache_dir=cache_dir,
            token=token,
            local_files_only=local_files_only,
        )
        return cls.from_tf(local_path, counts_head_only=counts_head_only)

    @classmethod
    def from_pretrained_ensemble(
        cls,
        repo_id=DEFAULT_HF_REPO,
        folds=range(1, DEFAULT_N_FOLDS + 1),
        *,
        pattern=DEFAULT_FOLD_PATTERN,
        revision=None,
        cache_dir=None,
        token=None,
        local_files_only=False,
        counts_head_only=False,
    ):
        """Download (if needed) and load the full pretrained `CLIPNET_TF` ensemble.

        Parameters
        ----------
        repo_id: str or os.PathLike
                Hugging Face repo ID (`'adamyhe/clipnet'`, optionally with
                `@revision`), `hf://owner/repo` URI, or local directory
                containing `fold_{i}.h5`. Defaults to `'adamyhe/clipnet'`.
        folds: iterable of int
                Fold indices to load. Defaults to `range(1, 10)` (all 9 folds).
        pattern: str
                Filename pattern formatted with `i=fold`. Defaults to
                `'fold_{i}.h5'`.
        revision: str, optional
                Hugging Face branch, tag, or commit hash.
        cache_dir: str or os.PathLike, optional
                Override the local Hugging Face cache directory.
        token: str or bool, optional
                Hugging Face authentication token.
        local_files_only: bool
                If True, only load from local cache without contacting the Hub.
        counts_head_only: bool
                Passed through to `from_tf()`.

        Returns
        -------
        models: list[CLIPNET_TF]
        """
        if not is_hf_source(repo_id) and os.path.isfile(os.fspath(repo_id)):
            raise ValueError(
                f"from_pretrained_ensemble expects a repository ID or directory, "
                f"got single file {repo_id!r}; use from_pretrained() instead."
            )
        paths = resolve_pretrained_paths(
            repo_id,
            folds=folds,
            pattern=pattern,
            revision=revision,
            cache_dir=cache_dir,
            token=token,
            local_files_only=local_files_only,
        )
        return [cls.from_tf(p, counts_head_only=counts_head_only) for p in paths]
