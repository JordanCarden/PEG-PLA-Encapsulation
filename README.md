# Small-molecule encapsulation in PEG–PLA nanocarriers

This repository contains the encapsulation efficiency (EE) models and analyses for *Machine-learning of Small-Molecule Encapsulation in PEG–PLA Nanocarriers Beyond Hydrophobicity* by Shubhadeep Nag, Jordan Carden and Yaxin An (manuscript).

The target is the molecular dynamics estimate of EE on a 0–1 scale. The 1,295 molecules yield 1,200 distinct coarse-grained molecular graphs. Molecules with identical labeled graphs share one group and contribute their mean EE. Each graph appears in exactly one held-out fold.

## Reproduce Figure 2b

Run from the repository root with Python 3.12. The following commands use a Linux shell. Evaluation reads the archived predictions and requires no training or GPU.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ee.data
python -m ee.evaluate
```

The first module reconstructs the graphs, verifies the 23 descriptors in Table S1 and checks all five splits. Some inner strata have fewer than ten members, so scikit-learn may warn during split reconstruction. The second module writes fold means and sample standard deviations for MAE, RMSE and R² to `runs/performance.csv`, along with size counts, Spearman correlations, descriptor importance and first-shell motif summaries. Use `--output DIR` to redirect analysis or training outputs.

| Model | Mean MAE | Mean R² |
|---|---:|---:|
| Ridge | 0.0913 | 0.8091 |
| Random forest | 0.0917 | 0.8397 |
| MLP | 0.0768 | 0.8732 |
| GCN | 0.0544 | 0.9347 |
| GAT | 0.0457 | 0.9545 |
| GINE | 0.0406 | 0.9594 |
| EC-MPNN | 0.0385 | 0.9617 |

## Predict EE with the EC-MPNN

```bash
python -m zipfile -e data/molecules.zip runs/itp
python -m ee.interpret predict runs/itp/HEaSC00432.itp
python -m ee.interpret verify
```

Replace the example with one or more compatible Martini ITP paths. Use the example's `[ atoms ]` and `[ bonds ]` format, consecutive one-based atom indices, explicit charge and mass, and bond function, length and force constant. Bead types must occur in [the vocabulary](data/bead_type_to_id.json). The parser expects self-contained files without preprocessor directives. The study covers molecules with 1–15 beads under the paper's simulation conditions.

Each checkpoint uses normalization fitted on its own training subset. `predict.csv` contains five predictions per molecule, one per fold model. Average these for an ensemble estimate. For an unbiased comparison on study molecules use `verify.csv`, which uses only the model that held each graph out.

## Refit models

```bash
python -m ee.train mlp
python -m ee.train edgeconv --fold 1
python -m ee.train ridge --fold 1 --search
```

Choose `ridge`, `rf`, `mlp`, `gcn`, `gat`, `gine` or `edgeconv` (EC-MPNN). Without `--fold`, all five folds run. Each fold holds out 240 groups, reserves 96–97 for inner validation and fits on 863–864. The split seed is 121. Each fit uses 121 plus the fold number.

By default training selects the trial with the lowest archived inner MAE for each fold. Use `--search` to refit all 120 configurations per fold before selection. Graph training uses CUDA when available. New predictions go to `runs/<model>_<fold>.csv`. Compare by `graph_group` against [the archived predictions](results/predictions.csv). Numerical differences across training environments can affect early stopping. A CPU refit of GCN fold 1 differed from the archived predictions by up to 0.201 EE. The table above uses the archived run.

## Interpret predictions

```bash
python -m ee.interpret mlp
python -m ee.interpret pairs
python -m ee.interpret beads
```

- **MLP** writes `mlp.csv` with one signed SHAP value per descriptor and held-out graph. SI S6.4.1 uses one configuration (trial 25, lowest mean inner MAE) fitted separately in each fold. Figure 2b selects a configuration per fold.
- **Pairs** writes `pairs.csv` for the six Figure 3 molecules, averaging predictions and bead contributions across the five models.
- **Beads** writes `beads.csv` for all 1,200 held-out graphs. Exact enumeration scales as 2ⁿ for n beads. The signed values sum to predicted EE minus the fully masked baseline. Graph connectivity and global features stay fixed during masking.

## Inputs and archived results

| Files | Contents |
|---|---|
| [Molecules](data/molecules.csv) and [structures](data/molecules.zip) | Per-molecule EE, descriptors and matching ITP files keyed by filename stem. The graph builder reads the ZIP directly and uses the self-interactions in [NBFIX_table](data/NBFIX_table). |
| [Groups](data/groups.csv) and [folds](data/folds.csv) | Compound-to-graph mapping, representative, group mean EE and membership in each fold. |
| `data/*_trials.csv` and [validation](results/validation.csv) | Candidate settings and 4,200 inner validation scores keyed by model, fold and trial. |
| [MLP SHAP](results/mlp_shap.csv) and [bead Shapley values](results/bead_shapley.csv) | Held-out contributions keyed by graph group or by representative molecule and zero-based bead index. |
| [Checkpoints](checkpoints) | Five EC-MPNN state dictionaries, one per outer fold. |

### Additional simulation inputs

The log P baseline, hydrophobicity analyses and EE uncertainty analysis require separate simulation tables. Supply either or both options with one finite value per molecule, using the exact identifiers in `data/molecules.csv`.

```bash
python -m ee.evaluate --logp logP.csv --errors errors.csv
```

- `logP.csv` needs columns `molecule,logP` with thermodynamic integration values. The analysis averages by graph, fits the sigmoid on each fold's fit subset and reports attribution summaries below −2, from −2 through 3 inclusive, and above 3.
- `errors.csv` needs columns `molecule,EE_SE` with the framewise EE sample standard deviation divided by the square root of the valid frame count. Propagation to group means assumes independent trajectories.

These input tables, the coarse-grained molecule builder and the separate log P prediction GNN are outside this EE package.
