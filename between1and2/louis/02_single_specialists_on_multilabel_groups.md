# Notebook 2: Single-illness specialists on multi-illness images

File: `02_single_specialists_on_multilabel_groups.ipynb`
Helper module: `specialist_utils.py`
Run guide: `CLUSTER_RUN.md`

## 1. Purpose

This notebook tests the 18 existing specialists on images with 2 or more illnesses.
It answers one question: does one or more specialist give an alert on these images?
If yes, the specialists can work together as a warning system for radiologists.
The notebook does not train a model. It uses the saved specialists only.

## 2. Terms

The terms of Notebook 1 also apply (image, illness, specialist, solo image, combination, cardinality, split, cutoff, ROC-AUC).

| Term | Definition |
|---|---|
| Probability | The output of a specialist for one image, from 0 to 1. |
| Threshold | The probability at which a specialist gives an alert. Each specialist has two saved thresholds. |
| Alert | The result when the probability of a specialist is equal to or more than its threshold. |
| Warning mode | Alerts with `best_bal_thresh`. This threshold gives the best balanced accuracy. It gives more alerts. |
| Strict mode | Alerts with `best_acc_thresh`. This threshold gives the best accuracy. It gives fewer alerts. |
| Constituent | One illness of a combination. Example: *Edema* is a constituent of `Edema \| Lung Opacity`. |
| Warning rate | The percentage of images where one or more constituent specialists give an alert. |
| Group label recall | The mean percentage of the constituents of an image that get an alert. |
| Full detection rate | The percentage of images where all constituent specialists give an alert. |
| Recall | The percentage of images with an illness where the specialist of that illness gives an alert. |
| Healthy control | A random image with the label *No Finding*. |
| Healthy-control alert rate | The percentage of healthy controls where the same specialists give an alert (false alerts). |
| Lift | Warning rate minus healthy-control alert rate. |
| Masking | A decrease of recall when an illness occurs with other illnesses. |
| Parquet shard | One file of the Hugging Face dataset. The NIH dataset has 93 shards. The CheXpert dataset has 24 shards. |

## 3. Input files

| File | Content |
|---|---|
| `docs/merged_with_manual_split.csv` | 303,349 images with illnesses, split, age, sex, view and `original_index`. |
| `docs/SINGLE ON SINGLE.csv` | Saved ROC-AUC and thresholds of the 18 specialists. |
| `docs/all_xray_checkpoints/*.pt` | The 18 saved specialists. |
| `outputs/selected_groups_for_eval.csv` | The 143 combinations from Notebook 1. |
| Parquet shards (cluster folder `xray_data`) | The images from Hugging Face: NIH (42 GB) and CheXpert (11 GB). |

## 4. Output files

The notebook writes all output files to `outputs/nb2/`.

| File | Content |
|---|---|
| `eval_images.csv` | The 35,443 images of the run, with their role. |
| `alignment_check.csv` | Comparison of 100 Hugging Face rows with the master table. |
| `reload_auc_check.csv`, `reload_auc_check.json` | ROC-AUC of each reloaded specialist, compared with its saved ROC-AUC. |
| `predictions.csv` | The probability of each specialist for each image. |
| `group_level_specialist_eval.csv` | One row for each combination and each mode. |
| `per_illness_in_groups_breakdown.csv` | Recall of each illness alone and in each cardinality. |
| `cardinality_summary_pairs_trios_quads_5plus.csv` | Results for each cardinality. |
| `healthy_control_false_alerts.csv` | False-alert rate of each specialist on healthy controls. |
| `03_…png`, `04_…png`, `05_…png` | The three figures. |

The test-split run writes the same files to `outputs/nb2_test_split/`. Its executed notebook is `02_single_specialists_on_multilabel_groups_TEST_SPLIT.ipynb`.

## 5. Procedure

Do the steps in `CLUSTER_RUN.md`. Do not run this notebook on your computer or on the login node.

1. Copy the project folder to the cluster.
2. Install the Python environment.
3. Download the images (one time only).
4. Send the job `cluster/run_nb2.slurm` to Slurm.
5. When the job ends, copy `outputs/nb2/` and the notebook back to your computer.

The job script asks for an RTX 6000 Ada GPU. PyTorch in our environment finds no driver on the other GPU type of the cluster (RTX PRO 6000 Blackwell).
The job script tests each Python environment on the GPU. It uses the first environment that operates correctly. If no environment operates, the job stops immediately.

If the GPU queue is too long, `cluster/run_nb2_cpu.slurm` runs the notebook on CPU only. It is much slower (hours, not minutes).

If a job stops before the end, send it again. The notebook saves one file for each parquet shard and does not process that shard again.
If you change the model code, delete the folders `chunks_sanity/` and `chunks_main/` of the output folder first. If you do not, the notebook uses the old probabilities again.

To run the notebook on the test split, send this command from the project folder on the cluster:

```bash
sbatch --export=ALL,NB2_EVAL_SPLIT=test,NB2_OUT_DIR=outputs/nb2_test_split,NB2_CONFIG=outputs/nb2_test_split_config.json,NB_OUT=02_single_specialists_on_multilabel_groups_TEST_SPLIT.ipynb cluster/run_nb2.slurm
```

The last runs (15 December 2026) took 12 minutes for the validation split and 9 minutes for the test split.

## 6. Description of the steps

### Step 0: Configuration

The cell writes the settings to `outputs/nb2_config.json`. All other cells read this file.
Environment variables from the job script can change the settings: image folders, split, output folder, test mode.

### Step 1: Make the evaluation image set

The cell selects images from the validation split only. Each image has one or more roles:

* Group image: the image is in one of the 143 selected combinations (17,563 images).
* Solo image: the image has one illness (12,234 images). It gives the reference recall.
* Healthy control: random *No Finding* image (5,000 images). It gives the false-alert rate.
* Sanity image: random image of the split (3,000 images). It is for the check in Step 3.

### Step 2: Check the image order

The column `original_index` gives the row of each image in the Hugging Face dataset.

1. The cell selects 50 random images from each dataset.
2. The cell reads the metadata of these rows from the parquet shards.
3. The cell compares age, sex and view (NIH) or the file path (CheXpert) with the master table.
4. If one row does not agree, the cell stops the notebook.

Result: 100 of 100 rows agree.

### Step 3: Check the reloaded specialists

The saved files contain the model weights only. The notebook builds the model again:

* Image branch: DenseNet-121, 1,024 features.
* Metadata branch: 6 features, then 32 features.
* Head: 1,056 features, then 256, then 1 probability.

The model class and the preprocessing are a copy of the training notebook (`carolina/SINGLE.ipynb`):

* Image: grey to RGB, resize to 224 × 224 pixels, ImageNet normalization.
* Activations: SiLU. An activation has no weights. Thus, it is not in the saved files.
* Metadata order: age, sex (male = 1, female = 0), CheXpert (1 or 0), frontal view, AP view, PA view.
* Age: age ÷ maximum age of the training set of the specialist. The maximum age is 95 for the ALL and NIH specialists and 90 for the CheXpert specialists.

The cell runs all specialists on the 3,000 sanity images. It compares each ROC-AUC with the ROC-AUC saved during training.

Result: mean absolute difference 0.025. For the 7 illnesses with 100 or more positive images in the sample, the mean absolute difference is 0.007. Larger differences occur for rare illnesses with 16 to 82 positive images. These differences come from the small sample. *Hernia* has no positive image in the sample.

Correction: the first version of this notebook used ReLU activations and other metadata (from a hand-off note). Its mean difference was 0.034. All results of that version are replaced in this document. The old result files are kept in `outdated_relu_version/` for the record. Do not use them.

### Step 4: Run the specialists

1. The cell reads the images one parquet shard at a time.
2. Each in-scope specialist calculates a probability for each image.
3. The cell writes one result file for each shard.
4. The cell joins the shard files into `predictions.csv`.

A specialist is out of scope when its illness does not exist in the dataset of the image. Example: the *Fibrosis* specialist (NIH only) on a CheXpert image. The result is empty for these pairs.

Result: 35,443 images in 6 minutes on one GPU.

### Step 5: Calculate the metrics

For each mode, the cell calculates these values:

* For each combination: warning rate with 95% confidence interval, group label recall, full detection rate, healthy-control alert rate and lift.
* For each illness: recall on solo images and recall in Pairs, Trios, Quads and 5+.
* For each cardinality: the same values for all images together.

### Step 6: Make the figures

* Figure 3 shows three rates for each cardinality and each mode: warning rate, group label recall and full detection rate.
* Figure 4 shows the recall of each illness alone and in each cardinality (warning mode).
* Figure 5 shows one point for each combination: warning rate against healthy-control alert rate.

## 7. Results

### 7.1 Results for each cardinality (validation split, warning mode)

| Cardinality | Images | Warning rate | Healthy-control alert rate | Group label recall | Full detection rate |
|---|---|---|---|---|---|
| Solo (reference) | 12,234 | 69.2% | — | 69.2% | 69.2% |
| Pairs | 11,010 | 93.3% | 26.6% | 80.4% | 67.5% |
| Trios | 5,223 | 98.9% | 35.1% | 86.3% | 66.6% |
| Quads | 1,278 | 99.6% | 43.4% | 86.2% | 57.0% |
| 5+ | 52 | 100% | 48.8% | 85.8% | 44.2% |

### 7.2 Results for each cardinality (validation split, strict mode)

| Cardinality | Warning rate | Healthy-control alert rate | Full detection rate |
|---|---|---|---|
| Solo (reference) | 31.5% | — | 31.5% |
| Pairs | 66.7% | 7.1% | 24.7% |
| Trios | 87.8% | 10.1% | 13.4% |
| Quads | 93.8% | 11.7% | 5.6% |
| 5+ | 98.1% | 13.1% | 0.0% |

### 7.3 Main observations

1. In warning mode, the specialists give an alert on 93% to 100% of multi-illness images.
2. All 143 combinations have a warning rate above their healthy-control alert rate. The median lift is 0.48.
3. Warning mode also gives many false alerts. The same specialists give an alert on 27% to 49% of healthy controls.
4. With all 18 specialists together, warning mode gives an alert on 73.6% of healthy controls. Strict mode gives an alert on 9.2%.
5. Thus, strict mode is the usable setting for triage. It gives an alert on 67% of Pairs, 88% of Trios and 94% of Quads.
6. In warning mode, the specialists find all illnesses of the image on 67% of Pairs and Trios and on 57% of Quads.
7. In strict mode, the full detection rate is low: 25% for Pairs and 0% for 5+.

### 7.4 Results for each illness (validation split, warning mode)

* Illnesses with a higher recall in groups: *Lung Opacity* (0.57 alone, 0.92 in Quads), *Consolidation* (0.67 alone, 0.88 in Quads), *Edema* (0.82 alone, 0.91 in Quads) and *Pleural Effusion* (0.79 alone, 0.90 in Quads).
* Stable illnesses: *Cardiomegaly* (0.83 to 0.89), *Pneumothorax* (0.80 to 0.85) and *Atelectasis* (0.68 to 0.74).
* Illnesses with a lower recall in groups: *Enlarged Cardiomediastinum* (0.62 alone, 0.50 in Quads, 0.35 in 5+) and *Fracture* (0.77 alone, 0.62 in Quads).
* Weak combinations: *Atelectasis | Pleural Thickening* (65%), *Atelectasis | Pneumonia* (65%) and *Lung Lesion | Pleural Other* (67%).
* In strict mode, 8 specialists give almost no alert on solo images (recall 0.05 or less): *Consolidation*, *Enlarged Cardiomediastinum*, *Fibrosis*, *Fracture*, *Hernia*, *Pleural Other*, *Pleural Thickening* and *Pneumonia*.

### 7.5 Confirmation on the test split

The test split contains patients that the specialists did not use for training or for threshold tuning.
The notebook ran again on 36,257 test images with the same settings. Use these numbers in the report.

| Cardinality | Test images | Warning rate, test | Warning rate, validation | Healthy-control alert rate, test | Full detection rate, test |
|---|---|---|---|---|---|
| Solo (reference) | 12,694 | 70.1% | 69.2% | — | 70.1% |
| Pairs | 11,194 | 93.4% | 93.3% | 29.0% | 67.3% |
| Trios | 5,288 | 98.9% | 98.9% | 38.5% | 67.0% |
| Quads | 1,288 | 99.8% | 99.6% | 46.6% | 58.2% |
| 5+ | 61 | 100% | 100% | 52.1% | 42.6% |

Strict mode on the test split:

| Cardinality | Warning rate | Healthy-control alert rate | Full detection rate |
|---|---|---|---|
| Solo (reference) | 32.0% | — | 32.0% |
| Pairs | 65.1% | 8.4% | 24.0% |
| Trios | 87.9% | 12.1% | 14.2% |
| Quads | 94.4% | 13.9% | 6.1% |
| 5+ | 95.1% | 15.5% | 0.0% |

1. In warning mode, the test warning rates differ from the validation warning rates by 0.9 point or less.
2. In strict mode, the test warning rates differ from the validation warning rates by 1.6 points or less for Solo, Pairs, Trios and Quads, and by 3.0 points for 5+.
3. Thus, the results do not come from the threshold tuning.
4. In warning mode, all 143 combinations have a warning rate above their healthy-control alert rate. The median lift is 0.50.
5. In strict mode, 136 of the 143 combinations are above their healthy-control alert rate. The 7 other combinations get no alert. They have 2 to 36 test images.
6. With all 18 specialists together, warning mode gives an alert on 73.7% of healthy test images. Strict mode gives an alert on 9.9%.
7. Step 3 on the test split: mean absolute ROC-AUC difference 0.032. For the 8 illnesses with 100 or more positive images, the mean absolute difference is 0.010. This comparison uses test images and a ROC-AUC saved on validation images. Thus, the notebook prints its Step 3 warning on this split.

Notebook 3 (`03_hypothesis_tests.ipynb`) tests these results with statistical tests.

## 8. Limitations

* The specialists trained on all images of their dataset scope, multi-illness images included. They are not solo-only models.
* Part of the increase in groups can come from correlated findings. Example: the *Lung Opacity* specialist also gives alerts for effusion.
* The warning thresholds give the best balanced accuracy for one specialist at a time. They are not calibrated for 18 specialists together. This causes the 74% alert rate on healthy images.
* In strict mode, the system uses mostly 5 specialists: *Pleural Effusion*, *Lung Opacity*, *Edema*, *Cardiomegaly* and *Pneumothorax*. The other strict thresholds give few alerts.
* The thresholds were tuned on the validation split. The test split gives the same rates (section 7.5). Thus, this effect is small.
* The recalls of section 7.4 and Figure 4 use NIH and CheXpert images together. Recall is higher on CheXpert images, and group images come from CheXpert more often than solo images. Thus, these recalls make the increase in groups too large. Notebook 3 compares the recalls in each dataset.
* The 5+ cardinality has 52 validation images and 61 test images. Use its results as an indication only.
* The labels come from text analysis of radiology reports. Some labels are incorrect.

## 9. Conclusion

The 18 specialists contain real information about multi-illness images. On the test split, warning mode gives an alert on 93% to 100% of multi-illness images, but also on 74% of healthy images when all specialists run together. Strict mode gives an alert on 65% to 95% of multi-illness images and on 10% of healthy images. Thus, strict mode is the setting for triage. The specialists find the full list of illnesses on two thirds of Pairs at best. A full diagnosis needs larger and balanced multi-illness datasets, or thresholds calibrated for the specialists together.
