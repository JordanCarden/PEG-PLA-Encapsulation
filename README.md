# Small-molecule encapsulation in PEG–PLA nanocarriers

This repository contains the coarse-grained (CG) molecule generator, encapsulation efficiency (EE) and molecular log P prediction models, interpretation analyses, and numerical data for *Machine-learning of Small-Molecule Encapsulation in PEG–PLA Nanocarriers Beyond Hydrophobicity* by Shubhadeep Nag, Jordan Carden and Yaxin An (manuscript).

The library contains 1,295 molecular records representing 1,200 distinct CG molecular graphs. Molecules with identical labeled graphs share one group and contribute their mean EE and mean log P. EE is obtained from molecular dynamics simulations on a 0–1 scale. Reference log P values follow the audited v7 dataset. Each graph appears in exactly one held-out fold for each prediction task.

## Generate CG molecules

The [CG molecular builder](cg_builder) generates Martini bead topologies with specified bead numbers, bead types and ring sizes. It also generates three-dimensional coordinates using bond-length statistics and nonbonded overlap checks. The parameter files are included in [`cg_builder/data`](cg_builder/data).

Run the following from the repository root:

```bash
python -m pip install -r cg_builder/requirements.txt
cd cg_builder
python topo_generator.py --nbeads 10 --seed 42
python generator.py
cd ..
```

The scripts write `generated.itp`, the parameterized `res.itp`, `res.gro`, `molecule.png` and `molecule_3d.html` in the builder directory. Ring sizes and fixed bead counts can be specified with `--n3`, `--n4`, `--n5`, `--n6` and `--bead-weights`. See the [builder instructions](cg_builder/README.md) for details.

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

## Predict molecular log P with a single GNN

The [log P model](logp) uses the corrected v7 group-mean log P values of the 1,200 unique molecular graphs. It is an edge-conditioned message-passing GNN with a 32-dimensional bead-type embedding, five numerical node features, three bond features, eight global graph descriptors, three message-passing layers of width 128, global sum pooling and a linear scalar output. The reference log P is used directly as the regression target.

The hyperparameter search compared four candidate configurations using five fixed folds (840 training, 120 validation and 240 held-out graphs per fold). The [fold assignments](logp/fixed_original_folds) are provided separately from the EE-model folds. The configuration with the lowest mean inner-validation MAE used Huber loss (delta = 1), dropout 0.2, batch size 32, Adam learning rate 0.001 and weight decay 0.00001. Training used at most 180 epochs with validation-MAE checkpoint selection and early stopping. The deployment checkpoint was fitted to all 1,200 graphs for 34 epochs, based on the median selected epoch across folds.

### Five-fold predictive performance (Figure S7)

The following metrics are calculated from the pooled out-of-fold predictions, with one prediction from a held-out model per graph.

| MAE | RMSE | R² |
|---:|---:|---:|
| 0.576 | 1.121 | 0.819 |

| Molecular class | Number of graph groups | MAE |
|---|---:|---:|
| Single Martini bead | 155 | 0.704 |
| Linear (multiple beads) | 440 | 0.703 |
| Branched | 260 | 0.630 |
| Ring-containing | 345 | 0.314 |

The [search configuration](logp/results/search_plan.json), [validation scores](logp/results/validation_search.csv), [out-of-fold predictions](logp/results/out_of_fold_graph_predictions.csv), [class-wise errors](logp/results/single_GNN_MAE_by_architecture.csv) and [five selected checkpoints](logp/results/huber_loss) are archived. The [final single GNN](logp/results/final_single_GNN) includes its feature scalers, bead vocabulary and configuration.

From the repository root, install the log P dependencies and reproduce the parity and class-wise MAE plots using the archived predictions:

```bash
python -m pip install -r logp/requirements.txt
python logp/plot_figure_S7.py
```

Plots are saved under `logp/runs/figures`.

To predict log P with the final single model:

```bash
python -m zipfile -e data/molecules.zip runs/itp
python logp/src/inference.py --compounds HEaSC00432 --data-dir runs/itp --output runs/logp_predictions.csv
```

Use compatible Martini ITP files and the trained [bead vocabulary](logp/results/final_single_GNN/bead_type_to_id.json). To repeat the four-configuration search, five-fold evaluation and final all-data training, run `python logp/run_search.py`. New training output is written to `logp/runs`.

## Inputs and archived results

| Files | Contents |
|---|---|
| [Molecules](data/molecules.csv) and [structures](data/molecules.zip) | Per-molecule EE, descriptors and matching ITP files keyed by filename stem. The graph builder reads the ZIP directly and uses the self-interactions in [NBFIX_table](data/NBFIX_table). |
| [Groups](data/groups.csv) and [folds](data/folds.csv) | Compound-to-graph mapping, representative, group mean EE and membership in each fold. |
| `data/*_trials.csv` and [validation](results/validation.csv) | Candidate settings and 4,200 inner validation scores keyed by model, fold and trial. |
| [MLP SHAP](results/mlp_shap.csv) and [bead Shapley values](results/bead_shapley.csv) | Held-out contributions keyed by graph group or by representative molecule and zero-based bead index. |
| [Checkpoints](checkpoints) | Five EC-MPNN state dictionaries, one per outer fold. |
| [v7 molecular dataset](data/logP_all_v7.csv) | Corrected log P and EE for all 1,295 molecular records. |
| [v7 graph-group dataset](data/logP_all_v7_1200_graph_groups.csv) | Mean log P and EE for each of the 1,200 graph groups, representative compound and number of members. |
| [Log P input](data/logP.csv) and [EE standard errors](data/errors.csv) | Per-molecule values in the input format used by the EE evaluation script. |
| [Radial probability profiles](data/radial_profiles_high_EE_v7.zip) | Original trajectory-averaged radial profiles for the 630 member molecules of the 624 highly encapsulated graph groups. |
| [Interaction energies](data/interaction_energies_v7.csv) | Signed mean, SD and SEM for PLA–solute, PEG–solute, solute–water and solute–solute LJ interaction energies for all 1,295 molecular records. Energy units are kJ/mol and time units are ps; the averages cover the final 250 ns. |

### Additional simulation inputs

The log P baseline, hydrophobicity analyses and EE uncertainty analysis use the included simulation tables. Supply either or both options with one finite value per molecule, using the exact identifiers in `data/molecules.csv`.

```bash
python -m ee.evaluate --logp data/logP.csv --errors data/errors.csv
```

- `data/logP.csv` contains columns `molecule,logP` with exactly the same corrected reference log P values as `data/logP_all_v7.csv`. The analysis averages by graph, fits the sigmoid on each fold's fit subset and reports attribution summaries below −2, from −2 through 3 inclusive, and above 3.
- `data/errors.csv` contains columns `molecule,EE_SE` with the framewise EE sample standard deviation divided by the square root of the valid frame count. Propagation to group means assumes independent trajectories.

### Spatial distributions and interaction energies

- **Figure 4b** — [Selected graph groups](results/spatial/selected_624_graph_groups.csv), [regional radial probability distributions](results/spatial/mean_radial_profiles_by_logP_region.csv) and [summary](results/spatial/radial_profile_summary.csv). Graph groups with EE > 0.8 were selected using the corrected v7 dataset. Member profiles were averaged within each identical graph group before averaging the groups within each hydrophobicity region (log P < −2, −2 ≤ log P ≤ 3, and log P > 3). The three regions contain 13, 376 and 235 graph groups, respectively.
- **Figure S6** — [Normalized energies by graph group](results/interaction_energy/figure_S6_plotting_data.csv), [smoothed trends](results/interaction_energy/figure_S6_smoothed_trends.csv) and [Spearman correlations](results/interaction_energy/figure_S6_spearman.csv). Each signed interaction energy is divided by the number of CG beads in the solute and averaged over members of the corresponding graph group. The Spearman correlations with log P are −0.668, −0.549 and −0.420 for PLA–solute, PEG–solute and solute–solute, respectively.
