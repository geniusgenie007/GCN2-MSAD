# Graph-based detection of multi-step attacks using graph convolutional networks

Research software accompanying the article by Syed Usman Shaukat, Saad Khan and Simon Parkinson, University of Huddersfield.

**Article:** Journal of Information Security and Applications, 99 (2026), 104447.  
**DOI:** https://doi.org/10.1016/j.jisa.2026.104447

## Scope

- Phase 1: exploratory knowledge-graph reasoning using CVE, CWE and CAPEC-derived triples, TransE scoring and path-confidence experiments.
- Phase 3: PCRA++ (two GCN layers and a linear classifier) and GETrans++ (two GCN layers, batch normalisation and an MLP classifier) on CTU-13 and CICIDS2017 flow graphs.
- Phase 2 was deferred in the article. Its enterprise logs and associated source files are not distributed.

This is a recovered research-code release, not a certified reproduction of every published result. The supplied checkpoint evaluations have been run on the retained historical graphs. The raw-data-to-training pipeline and independent test protocol have not been fully revalidated. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the precise scope, commands and known differences.

## Repository structure

```text
phase1/
  data/kg_raw/                  # optional original knowledge-base inputs
  src/                          # scripts, prepared triples, historical outputs
    embeddings/                 # retained TransE artefacts
phase3/
  data/
    ctu13/raw/                  # user-supplied CTU-13 flow CSVs
    cicids2017/raw/              # user-supplied CICIDS2017 CSVs
    flows/                      # generated combined CSVs
    graphs_ctu13/                # pretrained checkpoints; graph inputs required
    graphs_cicids2017/           # pretrained checkpoints; graph inputs required
  src/                          # graph builders, models, trainers, evaluation
  verification/                 # four checkpoint replay reports and timings
README.md
REPRODUCIBILITY.md
requirements.txt
CHANGELOG.md
CITATION.cff
```

Large raw datasets, generated flow graphs, legacy pickle files, virtual environments and node-level probability exports are excluded. The original graph tensors are required to replay the supplied checkpoints exactly; rebuilding from the public raw sources is a separate experiment until graph equivalence is established.

## Installation

The reference environment is Windows, Python 3.11.9, PyTorch 2.4.1+cpu and PyG 2.5.3. A GPU is not required for the verified checkpoint evaluation. From the repository root in PowerShell:

```powershell
py -3.11 -m venv .venv
$python = (Resolve-Path ".venv\Scripts\python.exe").Path
& $python -m pip install --upgrade pip
& $python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
& $python -m pip install -r requirements.txt
& $python -m pip install --only-binary=:all: pyg_lib==0.4.0+pt24cpu torch_scatter==2.1.2+pt24cpu torch_sparse==0.6.18+pt24cpu torch_cluster==1.6.3+pt24cpu torch_spline_conv==1.2.2+pt24cpu -f https://data.pyg.org/whl/torch-2.4.0+cpu.html
& $python -m pip check
& $python -c "import torch, torch_geometric, pyg_lib, torch_scatter, torch_sparse; print(torch.__version__, torch_geometric.__version__)"
```

The existing reference environment passed dependency and import checks. The installation sequence above follows the matching CPU wheel series but has not been executed from a fresh environment. See [PyTorch installation](https://pytorch.org/get-started/previous-versions/) and [PyG installation](https://pytorch-geometric.readthedocs.io/en/2.6.1/install/installation.html) for platform-specific alternatives. On Linux, use the corresponding virtual-environment Python executable.

## Datasets

Obtain data directly from their maintainers and follow the relevant attribution and usage terms:

- [CTU-13, Stratosphere Laboratory](https://www.stratosphereips.org/datasets-ctu13/): labelled bidirectional flow files, covering 13 scenarios. Supply compatible CSVs with the original header and Label column.
- [CICIDS2017, Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/ids-2017.html): MachineLearningCSV archive.
- [NVD](https://nvd.nist.gov/), [CWE](https://cwe.mitre.org/) and [CAPEC](https://capec.mitre.org/): Phase-1 knowledge-base sources. Prepared triples are included; the original custom CAPEC sample is not supplied.

Do not mix raw datasets or use public traffic files that differ in schema without adapting the builders.

## Quick start: Phase 3 checkpoint evaluation

Place the matching, trusted historical .pt graphs in the locations listed in [REPRODUCIBILITY.md](REPRODUCIBILITY.md). The scripts do not download these large files. If they are not available, follow the separate fresh-experiment procedure rather than assuming regenerated graphs match the supplied checkpoints.

From the repository root:

```powershell
$python = (Resolve-Path ".venv\Scripts\python.exe").Path
Set-Location phase3/src
& $python -B run_cicids2017_pipeline.py
& $python -B run_ctu13_pipeline.py
```

These release wrappers are intended for evaluation, not automatic retraining or graph generation. The individual evaluator commands in the reproducibility guide were verified using the retained graphs; the new wrappers have been syntax-checked but not run end to end. By default, the evaluations use argmax. They evaluate all graph nodes, not an independently held-out test set.

## Dataset Availability

The prepared datasets and experimental graph artefacts are permanently archived on Zenodo.

- Dataset DOI: https://doi.org/10.5281/zenodo.25366063
- Associated article: https://doi.org/10.1016/j.jisa.2026.104447

The archive includes the retained Phase-1 knowledge-graph triples, Phase-3 preprocessed flow datasets, graph tensors, dataset attribution and SHA-256 checksums.


## Citation

```bibtex
@article{shaukat2026graph,
  title={Graph-based detection of multi-step attacks using graph convolutional networks},
  author={Shaukat, Syed Usman and Khan, Saad and Parkinson, Simon},
  journal={Journal of Information Security and Applications},
  volume={99},
  pages={104447},
  year={2026},
  publisher={Elsevier},
  doi={10.1016/j.jisa.2026.104447}
}
```

Cite the original dataset publications as well. The article is CC BY 4.0; the software and third-party artefacts have separate rights considerations. A software redistribution licence must be confirmed by the rights holders before public release.
