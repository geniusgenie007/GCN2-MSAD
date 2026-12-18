# Reproducibility guide

## 1. Verification status

The following checks were completed in the existing CPU environment (Python 3.11.9, PyTorch 2.4.1+cpu, PyG 2.5.3):

- Phase-1 Python source syntax and core PCRA/GC-PTransE module imports.
- Existing environment dependency consistency and core imports.
- Four Phase-3 model checkpoints: parameter compatibility with the corresponding model classes.
- Four Phase-3 whole-graph evaluations using retained graph tensors and checkpoints, with batch size 16,384 and argmax.
- Phase-1 metric recomputation from saved prediction scores.

The new release wrappers passed syntax checks. Fresh environment installation, raw-data reconstruction, full retraining, historical threshold operating points and independent temporal test performance are not verified by these checks.

## 2. Historical graph inputs and checkpoints

Place only trusted, matching graph artefacts in these locations, relative to the repository root:

| Dataset | Graph input (not bundled) | Bundled checkpoint |
|---|---|---|
| CTU-13 | phase3/data/graphs_ctu13/ctu13_pcra_pp_graph.pt | ctu13_pcra_pp_model.pth |
| CTU-13 | phase3/data/graphs_ctu13/ctu13_getrans_pp_graph.pt | ctu13_getrans_pp_model.pth |
| CICIDS2017 | phase3/data/graphs_cicids2017/cicids2017_pcra_pp_graph.pt | cicids2017_pcra_pp_model.pth |
| CICIDS2017 | phase3/data/graphs_cicids2017/cicids2017_getrans_pp_graph.pt | cicids2017_getrans_pp_model.pth |

The checkpoints use hidden dimension 128 and two output classes. The retained graph metadata are:

| Dataset | Nodes | Directed edges | Features | Class 0 | Class 1 |
|---|---:|---:|---:|---:|---:|
| CTU-13 | 19,976,700 | 19,976,300 | 6 | 19,532,001 | 444,699 |
| CICIDS2017 | 2,829,385 | 2,829,328 | 78 | 2,274,868 | 554,517 |

Both models' graphs for each dataset have these dimensions. The original graphs contain x, edge_index and y, but no train/validation/test masks. Matching shapes alone do not establish identical feature ordering or graph contents. Loading PyG objects involves deserialisation; use only verified, trusted artefacts. Do not load untrusted pickle or model files.

### Individual evaluation commands

From the repository root, with the virtual environment installed:

```powershell
$python = (Resolve-Path ".venv\Scripts\python.exe").Path
Set-Location phase3/src
foreach ($ds in @("ctu13","cicids2017")) {
    foreach ($model in @("pcra","getrans")) {
        $graph = "../data/graphs_$ds/${ds}_${model}_pp_graph.pt"
        $weights = "../data/graphs_$ds/${ds}_${model}_pp_model.pth"
        $out = "../runs/replay/$ds/$model"
        New-Item -ItemType Directory -Force -Path $out | Out-Null
        $argsList = @("--graph",$graph,"--model",$weights,"--output",$out,"--metrics_csv","$out/eval_times.csv","--batch_size","16384")
        if ($model -eq "getrans") {
            $argsList += @("--probs_out","$out/whole_graph_probs.csv")
        }
        & $python -B "evaluate_${model}_pp.py" @argsList
        if ($LASTEXITCODE -ne 0) { throw "Evaluation failed: $ds $model" }
    }
}
```

Use a new output path for additional runs. GETrans++ probability CSVs can be large. Neighbourhood batching limits peak message-passing memory; the graph and some preprocessing tensors still occupy host RAM.

### Recorded checkpoint replay (argmax)

| Dataset | Model | Accuracy | Positive precision | Positive recall | Positive F1 |
|---|---|---:|---:|---:|---:|
| CICIDS2017 | PCRA++ | 98.40% | 0.94 | 0.98 | 0.96 |
| CICIDS2017 | GETrans++ | 98.43% | 0.94 | 0.98 | 0.96 |
| CTU-13 | PCRA++ | 83.29% | 0.09 | 0.69 | 0.16 |
| CTU-13 | GETrans++ | 83.34% | 0.08 | 0.63 | 0.14 |

Precision/recall/F1 above are rounded as in the generated reports. The verification folders contain the classification reports, confusion matrices and timing CSVs. These are whole-graph scores, not independent hold-out estimates. The article also reports high-precision and other threshold operating points; the argmax replay is not a like-for-like reproduction of those points.

## 3. Fresh Phase-3 experiment (not a historical reproduction)

The following describes the recovered scripts and an explicit experimental configuration. It has not been run from raw data to completion since recovery. Use a separate output directory and do not overwrite the supplied checkpoints.

### Preprocessing

1. Put CTU-13 bidirectional flow files in phase3/data/ctu13/raw/ as CSV files, preserving the header and Label field. If supplied in .binetflow format, a compatible comma-separated file can be copied with a .csv extension; confirm the header and contents first.
2. Extract CICIDS2017 MachineLearningCSV files into phase3/data/cicids2017/raw/.
3. From phase3/src, run:

```powershell
& $python -B combine_ctu13_flows.py
& $python -B merge_cicids_csv.py
```

Expected outputs: ../data/flows/ctu13_combined_cleaned.csv and ../data/flows/cicids2017_combined_cleaned.csv. CTU-13 concatenates flow files; CICIDS2017 also drops incomplete rows. Merging is memory-intensive; ensure adequate RAM and disk space. File ordering and preprocessing versions may affect graph content.

### Graph creation

The retained generators convert numeric flow features to node features and chain adjacent rows within chunks. They do not, by themselves, guarantee capture-time sorting, session-level separation or five-tuple joins. CTU-13 botnet-token matching treats other labels (including unverified background) as class 0. For a new CICIDS2017 DDoS-only experiment, explicitly match DDoS; this differs from the positive count of the retained historical graph, whose exact label mapping remains unresolved.

Before running, confirm available arguments with --help on each generator and trainer. The following example uses 50,000-row chunks, explicit positive tokens and distinct outputs:

```powershell
New-Item -ItemType Directory -Force "../runs/fresh/ctu13","../runs/fresh/cicids2017" | Out-Null
foreach ($model in @("pcra","getrans")) {
    & $python -B "generate_graph_${model}_pp.py" --dataset ctu13 --csv "../data/flows/ctu13_combined_cleaned.csv" --out "../runs/fresh/ctu13/${model}_graph.pt" --chunk-size 50000 --label-col Label --attack-values botnet --match substring
    if ($LASTEXITCODE -ne 0) { throw "CTU-13 graph creation failed" }
    & $python -B "generate_graph_${model}_pp.py" --dataset cicids2017 --csv "../data/flows/cicids2017_combined_cleaned.csv" --out "../runs/fresh/cicids2017/${model}_graph.pt" --chunk-size 50000 --label-col Label --attack-values ddos --match substring
    if ($LASTEXITCODE -ne 0) { throw "CICIDS2017 graph creation failed" }
}
```

Inspect label counts, feature dimensions and edge validity before training. These commands intentionally do not reuse the historical checkpoints.

### Training

The following is an exploratory configuration, not a verified record of the original training run. Both models use class-weighted cross-entropy and neighbourhood batches with the specified fan-outs. The recovered trainers do not demonstrate a separately held-out validation/test protocol.

```powershell
foreach ($ds in @("ctu13","cicids2017")) {
    foreach ($model in @("pcra","getrans")) {
        $dir = "../runs/fresh/$ds"
        & $python -B "train_${model}_pp.py" --graph "$dir/${model}_graph.pt" --save "$dir/${model}_model.pth" --epochs 50 --lr 0.01 --batch-size 4096 --num-neighbors "10,5" --hidden-dim 128 --loss-type ce --metrics_csv "$dir/${model}_train_times.csv" --seed 42
        if ($LASTEXITCODE -ne 0) { throw "Training failed: $ds $model" }
    }
}
```

For evaluation, use the individual evaluator procedure above with the newly generated graph and model paths. Use a fresh directory for every training run to avoid checkpoint interference. Full-size training is computationally demanding. A successful run on these graphs does not establish out-of-session generalisation.

### Thresholds and data partitioning

The recovered evaluation scripts accept --threshold (e.g. 0.95). The threshold sweep script accepts probability exports; inspect eval_threshold.py --help. For a separate research experiment, choose the operating point using a validation set and report the final result on a disjoint test set. A sweep on the whole-graph probability export is descriptive only and cannot substantiate validation-only selection.

The article (Sections 5.3, 5.3.1 and 8.4) describes session-aligned splits and validation-only threshold selection. The recovered artefacts and scripts do not independently substantiate those controls: stored graphs have no masks, and the reviewed training/evaluation paths can use all nodes. NeighbourLoader alone does not enforce split isolation. Thus the current release cannot demonstrate leakage-free evaluation. An independently held-out protocol, fitted preprocessing on training data, and explicit split manifests are needed before making that claim.

## 4. Phase 1: replay of retained prediction artefacts

From the repository root:

```powershell
$python = (Resolve-Path ".venv\Scripts\python.exe").Path
Set-Location phase1/src
& $python -B evaluate_phase1_metrics__v1_0.py
& $python -B analyze_phase1_results__v1_0.py
& $python -B evaluation_gcptranse__v1_1__metrics_against_testset.py
```

These commands use the retained predictions_gcptranse_with_transe.csv. The first two write separately named reproduced outputs, preserving the historical CSVs. The test-set comparison prints precision at k.

The prepared knowledge graph contains 15,914 triple records (excluding the header), with 15,864 training records and 50 test records in the saved split. No validation file is supplied. The split has no identical triples shared between its train and test files, but 55 duplicates exist in the original triple records. The retained embedding metadata include all 50 nominal test triples; training provenance and independence therefore cannot be confirmed.

The retained TransE model uses 100-dimensional embeddings. The original full-data and training-split scripts are included for reference; both write to the same embeddings directory. Do not execute them in the release directory if you wish to preserve the retained artefacts. Run retraining in a separate copy and verify CSV headers, split construction, entity coverage and checkpoint lineage.

### Corrections made during recovery

TransEScore in the retained prediction CSV is negative L1 distance, so a larger value represents a better-ranked candidate. The two metric scripts previously interpreted the score in the opposite direction. The test-set evaluator also interpreted the prediction CSV column order incorrectly. These evaluation issues have been corrected in the recovered scripts.

| Phase-1 measure | Historical saved result | Corrected recomputation |
|---|---:|---:|
| Accuracy | 0.8088 | 0.7751 |
| Precision | 0.2837 | 0.1153 |
| Recall | 0.1917 | 0.0779 |
| F1 | 0.2288 | 0.0930 |
| Mean rank | 74.64 | 122.36 |
| Hits@10 | 92% | 34% |
| Top-5 APT-relevance hit rate (article) | 72% | 22% (11/50) |

Corrected global Precision@5, @10 and @20 were all zero in the retained test-triple comparison. The APT-relevance probes assess matches against predefined CWE lists; they are not direct detection of observed APT incidents. The two evaluation scripts use different lists, and the historical metrics cannot be treated as reproduced. The retained path-confidence scripts are separate experimental components, not evidence that every stage of the published GC-PTransE architecture was fully integrated.

## 5. Reporting

When citing results, distinguish historical published values, the recovered checkpoint replay, and new experiments. Keep environment versions, dataset source and order, graph hashes, masks, preprocessing parameters, random seeds, thresholds, checkpoint hashes and raw metric counts with each run. Do not treat the archived comparison CSVs as independently reproduced baselines.
