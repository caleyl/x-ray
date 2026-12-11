# Notebook 1: Combination distribution and cutoff selection

File: `01_group_distribution_and_cutoff_selection.ipynb`

## 1. Purpose

This notebook selects the illness combinations to test in Notebook 2.
Notebook 2 runs the 18 single-illness specialists on these combinations.
The selection uses a relative cutoff, not a fixed number of images.

## 2. Terms

| Term | Definition |
|---|---|
| Image | One frontal chest X-ray from the NIH or CheXpert dataset. |
| Illness | One of the 18 confirmed findings in the dataset, for example *Edema*. |
| Specialist | A trained model that detects one illness. The project has 18 specialists. |
| Solo image | An image with exactly one illness. Each specialist trains and validates on solo images. |
| Combination | The sorted set of illnesses on one image, for example `Lung Opacity \| Pleural Effusion`. |
| Cardinality | The number of illnesses in a combination: Pair (2), Trio (3), Quad (4) or 5+ (5 or more). |
| Rarest constituent | The illness in a combination that has the fewest solo images. |
| Relative size | `pct_of_rarest_solo` = 100 × images in the combination ÷ solo images of the rarest constituent. |
| Split | The patient-level partition of the data: train (70%), validation (15%) and test (15%). One patient is in one split only. |
| Cutoff | The rule that keeps or removes a combination. |
| ROC-AUC | A score from 0.5 (random) to 1.0 (perfect) for the ranking quality of a model. |

Note: "Threshold" in this project means the decision value of a specialist. "Cutoff" means the selection rule for combinations.

## 3. Input files

All input files are in `docs/`.

| File | Content |
|---|---|
| `merged_with_manual_split.csv` | 303,349 images with their illnesses (`positive_labels`), illness count (`label_count`) and split (`manual_split`). |
| `SINGLE ON SINGLE.csv` | Validation ROC-AUC and decision thresholds of the 18 specialists. |

## 4. Output files

The notebook writes all output files to `outputs/`.

| File | Content |
|---|---|
| `01_solo_counts.csv` | Solo images per illness and split, with the ROC-AUC of the specialist. |
| `01_combo_table.csv` | One row per combination, with its size per split and its relative size. |
| `01_group_distribution_and_single_comparison.png` | Figure with 4 panels (A to D) on the distribution. |
| `02_cutoff_sensitivity.csv` | Results of 9 candidate cutoffs. |
| `02_cutoff_sensitivity_curves.png` | Figure with the results of the candidate cutoffs. |
| `selected_groups_for_eval.csv` | The selected combinations. This file is the input of Notebook 2. |

## 5. Procedure

1. Put the three input files in `docs/`.
2. Open the notebook from the project folder.
3. Run all cells in sequence.
4. If the runtime disconnects, run the next cell again.
5. Make sure that `outputs/` contains the six output files.

Each code cell is self-contained. It loads its libraries and its input files again. It saves its result before it ends. Thus, a disconnection does not cause a loss of results.

## 6. Description of the steps

### Step 1: Make the combination table

1. The cell reads the illnesses of each image.
2. The cell sorts the illnesses of each image. Thus, `B | A` and `A | B` are the same combination.
3. The cell removes "No Finding" and empty values.
4. The cell compares the number of illnesses with `label_count`. The two values agree on all 303,349 images.
5. The cell counts the solo images of each illness.
6. The cell counts the images of each combination in each split.
7. The cell finds the rarest constituent of each combination and calculates its relative size.

### Step 2: Show the distribution

The cell makes one figure with four panels.

* **Panel A** shows the combinations in order of size, on logarithmic axes. Each cardinality has one line.
* **Panel B** shows the size of each combination against the solo images of its rarest constituent. Diagonal lines show 5%, 10% and 25%. A horizontal line shows the old cutoff of 100 images.
* **Panel C** shows the relative sizes for each cardinality as box plots.
* **Panel D** shows the solo images and the ROC-AUC of each specialist.

### Step 3: Compare candidate cutoffs

The cell tests 9 cutoffs:

* The old cutoff: more than 100 images in total.
* Eight relative cutoffs: relative size of 1, 2, 5, 10, 15, 20, 25 or 50% or more.

Each relative cutoff also requires 10 or more validation images. Notebook 2 uses the validation split. With fewer than 10 images, the 95% confidence interval of a recall is wider than ±30 points.

For each cutoff and each cardinality, the cell records these values:

* The number of combinations that the cutoff keeps.
* The number of validation images in these combinations.
* The percentage of all multi-illness images that these combinations contain.
* The number of illnesses that appear in one or more kept combinations.

### Step 4: Apply the selected cutoff

1. The cell applies the cutoff in `CHOSEN_PCT` (5) and `MIN_VAL` (10).
2. The cell gives each kept combination an identifier from `G001` to `G143`.
3. The cell writes `selected_groups_for_eval.csv`.
4. The cell lists the combinations that the new cutoff adds or removes, compared with the old cutoff.

To change the cutoff, change `CHOSEN_PCT` or `MIN_VAL` and run the cell again.

## 7. Results

### 7.1 Dataset

| Category | Images |
|---|---|
| All images | 303,349 |
| No illness or uncertain illness only | 90,435 |
| One illness (solo) | 81,802 |
| Two or more illnesses | 131,112 (43%) |

The 131,112 multi-illness images form 1,548 different combinations.

| Cardinality | Combinations | Images | Validation images | Median size | Combinations > 100 images |
|---|---|---|---|---|---|
| Pairs | 127 | 75,159 | 11,291 | 96 | 63 |
| Trios | 395 | 41,412 | 6,136 | 10 | 45 |
| Quads | 522 | 12,295 | 1,876 | 3 | 20 |
| 5+ | 504 | 2,246 | 322 | 1 | 2 |

### 7.2 Distribution

* The distribution has a long tail. A small number of combinations holds most images.
* One pair, *Lung Opacity | Pleural Effusion*, holds 20,115 images.
* The median combination size decreases fast when the cardinality increases.
* The solo images per illness go from 110 (*Hernia*) to 26,984 (*Lung Opacity*).
* Large combinations contain common illnesses. Combinations with rare illnesses are small in absolute size.

### 7.3 Problem with the old cutoff

The old cutoff keeps a combination if it has more than 100 images. This rule has two errors:

* It removes combinations of rare illnesses that are a large part of that illness. Example: *Lung Opacity | Pleural Other | Pneumothorax* has 61 images, which is 14.1% of the solo *Pleural Other* images.
* It keeps combinations that are a small part of a common illness. Example: *Edema | Pneumothorax* has 235 images, which is 3.5% of the solo *Pneumothorax* images.

### 7.4 Candidate cutoffs

| Cutoff | Combinations | Validation images | Image coverage | Illnesses |
|---|---|---|---|---|
| Old: > 100 images | 130 | 17,516 | 89.2% | 17 |
| ≥ 1% | 174 | 18,090 | 91.7% | 17 |
| ≥ 2% | 172 | 18,066 | 91.6% | 17 |
| **≥ 5%** | **143** | **17,563** | **89.2%** | **17** |
| ≥ 10% | 86 | 16,134 | 81.9% | 17 |
| ≥ 15% | 61 | 15,208 | 77.0% | 17 |
| ≥ 20% | 46 | 14,331 | 72.5% | 16 |
| ≥ 25% | 39 | 13,630 | 69.1% | 15 |
| ≥ 50% | 19 | 10,070 | 50.9% | 10 |

Combinations kept per cardinality:

| Cutoff | Pairs | Trios | Quads | 5+ |
|---|---|---|---|---|
| Old: > 100 images | 63 | 45 | 20 | 2 |
| ≥ 5% | 67 | 47 | 27 | 2 |
| ≥ 10% | 51 | 27 | 8 | 0 |

## 8. Cutoff decision

**Selected cutoff: relative size of 5% or more, and 10 or more validation images.**

Reasons:

1. From 1% to 5%, the curves are flat. The cutoff removes small combinations only.
2. Above 5%, the curves drop. At 10%, Quads decrease from 27 to 8 combinations, and the 5+ cardinality has no combinations.
3. Thus, 5% is the highest cutoff that keeps all four cardinalities.
4. The cutoff keeps 17 of the 18 illnesses.
5. The image coverage (89.2%) is equal to the coverage of the old cutoff.

The selected cutoff keeps 143 combinations with 17,563 validation images:

| Cardinality | Combinations | Validation images |
|---|---|---|
| Pairs | 67 | 11,010 |
| Trios | 47 | 5,223 |
| Quads | 27 | 1,278 |
| 5+ | 2 | 52 |

Compared with the old cutoff:

* The new cutoff adds 24 combinations. These contain rare illnesses: *Lung Lesion*, *Pneumonia*, *Pleural Other*, *Emphysema*, *Fibrosis*, *Fracture* and *Enlarged Cardiomediastinum*.
* The new cutoff removes 11 combinations. These have more than 100 images but less than 5% of their rarest constituent. Most contain *Pneumothorax*, *Consolidation* or *Nodule*.

## 9. Limitations

* *Hernia* has no selected combination. Its largest combination has 21 images, which gives fewer than 10 validation images.
* The 5+ cardinality has 2 combinations and 52 validation images. Use its results in Notebook 2 as an indication only.
* The labels come from text analysis of radiology reports. Some labels are incorrect.

## 10. Next step

Notebook 2 reads `selected_groups_for_eval.csv`. For each combination, it runs the specialist of each constituent illness on the validation images. It then calculates the alert rate and the recall of each illness in the combination.
