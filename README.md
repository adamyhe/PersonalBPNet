# PersonalBPNet

[![PyPI](https://img.shields.io/pypi/v/personalbpnet.svg)](https://pypi.org/project/personalbpnet/)
[![CI](https://github.com/adamyhe/PersonalBPNet/actions/workflows/ci.yml/badge.svg)](https://github.com/adamyhe/PersonalBPNet/actions/workflows/ci.yml)
[![PyPI Downloads](https://static.pepy.tech/personalized-badge/personalbpnet?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads)](https://pepy.tech/projects/personalbpnet)
[![Nature Genetics](https://img.shields.io/badge/Nature%20Genetics-10.1038%2Fs41588--026--02865--8-blue)](https://doi.org/10.1038/s41588-026-02865-8)

A PyTorch library of [BPNet](https://github.com/jmschrei/bpnet-lite)-family models for predicting base-resolution genomic signal (e.g., PRO-cap read coverage) from DNA sequence, plus CLI tools for prediction and attribution.

- **PersonalBPNet** — `bpnetlite.bpnet.BPNet`, with a `fit()` that validates against a PyTorch `DataLoader` instead of holding the whole validation set in memory.
- **CLIPNET** — `PersonalBPNet` plus batch normalization; PyTorch port of the original TensorFlow [CLIPNET](https://github.com/Danko-Lab/clipnet).
- **ProCapNet** — `BPNet` with a masked profile loss, improving attributions (from [ProCapNet](https://github.com/kundajelab/ProCapNet)).
- **PauseNet** — transfer-learns a base-resolution model to predict a single scalar phenotype per locus.
- **CLIPNET_TF** — the original TensorFlow CLIPNET architecture in PyTorch, loading its published weights. It comes with fast DeepLIFT/SHAP, in silico mutagenesis, PISA and feature interaction map (DFIM) engines written for it.

## Install

With [uv](https://docs.astral.sh/uv/):

```sh
uv add personalbpnet
```

Or with pip:

```sh
pip install personalbpnet
```

To load TensorFlow-trained weights (requires `h5py` and `huggingface-hub`), install with the `tf` extra: `uv add "personalbpnet[tf]"` or `pip install "personalbpnet[tf]"`.

Installing from source, for local development, is covered in [CONTRIBUTING.md](CONTRIBUTING.md).

## Documentation

| | |
| --- | --- |
| [docs/clipnet.md](docs/clipnet.md) | `PersonalBPNet` and `CLIPNET`, incl. pretrained weights |
| [docs/clipnet-tf.md](docs/clipnet-tf.md) | `CLIPNET_TF`: the original TensorFlow CLIPNET weights, and fast DeepLIFT/SHAP, ISM, PISA and DFIM for them |
| [docs/procapnet.md](docs/procapnet.md) | `ProCapNet` |
| [docs/pausenet.md](docs/pausenet.md) | `PauseNet` |
| [docs/cli.md](docs/cli.md) | `clipnet`, `pausenet`, and `clipnet_tf` command line tools |
| [examples/promoter_interpretation](examples/promoter_interpretation/) | Comparing attribution references for `CLIPNET_TF` at 11 promoters, and a DFIM heatmap of the IRF4 promoter |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Installing from source and local development |

This package is under active development; APIs may change between releases. See [CHANGELOG.md](CHANGELOG.md).

## Citing

If you use this software, please cite the CLIPNET paper (preferred citation; see [CITATION.cff](CITATION.cff)):

- He & Danko (2026). [Dissection of core promoter syntax through single-nucleotide-resolution modeling of transcription initiation](https://doi.org/10.1038/s41588-026-02865-8). *Nature Genetics*. — CLIPNET

If you use `ProCapNet` or the underlying `BPNet` architecture (via the `bpnet-lite` dependency), please also cite:

- Avsec et al. (2021). [Base-resolution models of transcription-factor binding reveal soft motif syntax](https://doi.org/10.1038/s41588-021-00782-6). *Nature Genetics* 53:354–366. — BPNet
- Cochran et al. (2026). [Dissecting the cis-regulatory syntax of transcription initiation with deep learning](https://doi.org/10.1038/s41588-026-02863-w). *Nature Genetics*. — ProCapNet

## License

[MIT](LICENSE)
