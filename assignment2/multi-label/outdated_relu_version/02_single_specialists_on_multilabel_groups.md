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
| Parquet shards (cluster folder `~/xray_data`) | The images from Hugging Face: NIH (42 GB) and CheXpert (11 GB). |

## 4. Output files

The notebook writes all output files to `outputs/nb2/`.

| File | Content |
|---|---|
| `eval_images.csv` | The 35,443 images of the run, with their role. |
| `alignment_check.csv` | Comparison of 100 Hugging Face rows with the master table. |
| `architecture_check.csv`, `architecture_choice.json` | Reproduced ROC-AUC and the selected model variant. |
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

The job script tests each Python environment on the GPU. It uses the first environment that operates correctly. If no environment operates, the job stops immediately.

If the GPU queue is too long, send `cluster/run_nb2_cpu.slurm` (CPU only). This backup job writes to `outputs/nb2_cpu/`. It can run at the same time as the GPU job.

If a job stops before the end, send it again. The notebook saves one file for each parquet shard and does not process that shard again.

To run the notebook on the test split, send this command from the project folder on the cluster:

```bash
sbatch --time=04:00:00 --export=ALL,NB2_EVAL_SPLIT=test,NB2_OUT_DIR=outputs/nb2_test_split,NB2_CONFIG=outputs/nb2_test_split_config.json,NB_OUT=02_single_specialists_on_multilabel_groups_TEST_SPLIT.ipynb cluster/run_nb2_cpu.slurm
```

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

The model author confirmed the preprocessing:

* Image: grey to RGB, resize to 224 × 224 pixels, ImageNet normalization.
* Age: missing age = 50, then (age − 50) ÷ 20.
* Metadata order: age, male, female, NIH, CheXpert, AP view.

One detail is not in the saved files: a ReLU after the metadata branch, or no ReLU. The cell tests the two variants on the 3,000 sanity images. It keeps the variant with the smaller difference from the saved ROC-AUC.

Result: the variant with ReLU. Mean difference: 0.034. For the 7 illnesses with 100 or more positive images in the sample, the mean difference is −0.005. Larger differences occur for rare illnesses with 16 to 69 positive images. These differences come from the small sample. *Hernia* has no positive image in the sample.

### Step 4: Run the specialists

1. The cell reads the images one parquet shard at a time.
2. Each in-scope specialist calculates a probability for each image.
3. The cell writes one result file for each shard.
4. The cell joins the shard files into `predictions.csv`.

A specialist is out of scope when its illness does not exist in the dataset of the image. Example: the *Fibrosis* specialist (NIH only) on a CheXpert image. The result is empty for these pairs.

Result: 35,443 images. A CPU run gave the same probabilities (largest difference: 0.005).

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

### 7.1 Results for each cardinality (warning mode)

| Cardinality | Images | Warning rate | Healthy-control alert rate | Group label recall | Full detection rate |
|---|---|---|---|---|---|
| Solo (reference) | 12,234 | 45.5% | — | 45.5% | 45.5% |
| Pairs | 11,010 | 77.1% | 11.2% | 53.9% | 30.7% |
| Trios | 5,223 | 91.5% | 15.2% | 57.9% | 19.7% |
| Quads | 1,278 | 96.2% | 18.2% | 57.7% | 11.5% |
| 5+ | 52 | 96.2% | 22.1% | 52.3% | 3.8% |

### 7.2 Results for each cardinality (strict mode)

| Cardinality | Warning rate | Healthy-control alert rate |
|---|---|---|
| Pairs | 30.6% | 2.1% |
| Trios | 46.1% | 3.1% |
| Quads | 54.6% | 3.6% |
| 5+ | 51.9% | 4.0% |

### 7.3 Main observations

1. The warning rate increases with the number of illnesses: 77% for Pairs, 92% for Trios, 96% for Quads.
2. All 143 combinations have a warning rate above their healthy-control alert rate. The median lift is 0.67.
3. The full detection rate decreases with the number of illnesses: from 31% for Pairs to 4% for 5+.
4. Thus, the specialists find that an image is abnormal. They do not find the full list of illnesses.

### 7.4 Results for each illness (warning mode)

* Stable illnesses: *Pneumothorax*, *Cardiomegaly* and *Pleural Effusion* have the same recall alone and in groups (0.58 to 0.77).
* Illnesses with a higher recall in groups: *Lung Opacity* (0.41 alone, 0.71 in Quads) and *Edema* (0.41 alone, 0.62 in 5+).
* Masked illnesses: *Atelectasis* (0.44 alone, 0.24 in Quads, 0.20 in 5+) and *Enlarged Cardiomediastinum* (0.24 alone, 0.06 in 5+).
* Weak combinations contain only rare or subtle illnesses. Examples: *Lung Lesion | Pleural Other* (8%), *Atelectasis | Fibrosis* (21%).

### 7.5 Confirmation on the test split

The test split contains patients that the specialists did not use for training or for threshold tuning.
The notebook ran again on 36,257 test images with the same settings.

| Cardinality | Test images | Warning rate, test | Warning rate, validation | Healthy-control alert rate, test |
|---|---|---|---|---|
| Solo (reference) | 12,694 | 46.6% | 45.5% | — |
| Pairs | 11,194 | 75.8% | 77.1% | 12.9% |
| Trios | 5,288 | 91.6% | 91.5% | 17.8% |
| Quads | 1,288 | 97.3% | 96.2% | 20.9% |
| 5+ | 61 | 95.1% | 96.2% | 24.9% |

1. In warning mode, the test rates differ from the validation rates by 1.3 points or less.
2. In strict mode, the test rates differ from the validation rates by 2.7 points or less.
3. Thus, the results do not come from the threshold tuning.
4. 142 of the 143 combinations have a warning rate above their healthy-control alert rate.
5. The exception is *Lung Lesion | Pleural Other*. It has only 2 test images.
6. All 133 combinations with 10 or more test images have a warning rate above their healthy-control alert rate.
7. Step 3 on the test split: mean ROC-AUC difference 0.031. For the 8 illnesses with 100 or more positive images, the mean difference is +0.003.

## 8. Limitations

* The specialists trained on all images of their dataset scope, multi-illness images included. They are not solo-only models.
* Part of the increase in groups can come from correlated findings. Example: the *Lung Opacity* specialist also gives alerts for effusion.
* The solo recall (45.5%) is low because the thresholds were tuned on all positive images. Multi-illness images are easier to detect.
* With all 18 specialists together, warning mode gives an alert on 35% of healthy images. Strict mode gives an alert on 1.9%.
* The thresholds were tuned on the validation split. The test split gives the same rates (section 7.5). Thus, this effect is small.
* The 5+ cardinality has 52 validation images and 61 test images. Use its results as an indication only.
* The labels come from text analysis of radiology reports. Some labels are incorrect.

## 9. Conclusion

The 18 specialists give an alert on 76% to 97% of multi-illness images on the test split. This rate is much higher than their false-alert rate on healthy images. The specialists cannot give the full list of illnesses. This limit comes from the small number of multi-illness examples. Larger and balanced multi-illness datasets are necessary for a full diagnosis.
