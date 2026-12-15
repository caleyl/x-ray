# Notebook 3: Hypothesis tests on the specialist warning system

File: `03_hypothesis_tests.ipynb`
Helper module: `specialist_utils.py`

## 1. Purpose

Notebook 2 gives rates. This notebook tests if the differences between these rates are real or can come from chance.
The notebook does not run a model. It reads the result files of Notebook 2 only. It runs on a laptop in some seconds.

## 2. Terms

The terms of Notebooks 1 and 2 also apply.

| Term | Definition |
|---|---|
| H0 (null hypothesis) | The statement "there is no difference". A test tries to reject it. |
| p-value | The probability of a difference this large or larger if H0 is true. |
| α (significance level) | The limit for the p-value. This notebook uses α = 0.05. |
| Holm correction | A correction of the p-values when one question needs many tests. It keeps the probability of one or more false positives below α. |
| Effect size | The size of a difference, here in percentage points with a 95% confidence interval. |
| Cramér's V | The strength of the link in a chi-square test, from 0 (no link) to 1 (perfect link). |

## 3. Input and output files

Input: `outputs/nb2_test_split/eval_images.csv` and `predictions.csv` (test split), `docs/SINGLE ON SINGLE.csv` (thresholds) and `docs/merged_with_manual_split.csv` (patient of each image).
To use a different result folder, set the environment variable `NB3_RESULTS_DIR`.

The notebook writes all output files to `outputs/nb3_hypothesis_tests/`.

| File | Content |
|---|---|
| `h1_specialist_vs_healthy.csv` | H1: one row for each specialist. |
| `h2_warning_vs_healthy_per_combination.csv` | H2: one row for each combination. |
| `h3_chi_square.csv`, `h3_neighbour_comparisons.csv` | H3: chi-square tests and comparisons between neighbour cardinalities. |
| `h4_solo_vs_in_group_recall.csv` | H4: one row for each illness and each dataset. |
| `hypothesis_tests_summary.csv` | One row for each hypothesis. |
| `06_solo_vs_in_group_recall_test.png` | Figure 6: recall in groups minus recall alone, with 95% confidence interval. |

## 4. Procedure

1. Run Notebook 2 on the test split first (see `CLUSTER_RUN.md`).
2. Install the packages of `requirements.txt` (`scipy` and `statsmodels` are for this notebook).
3. Run all cells of `03_hypothesis_tests.ipynb` from the project folder.

## 5. The four hypotheses

All tests use warning mode (`best_bal_thresh`) on the test split.

| # | Question | H0 | Test |
|---|---|---|---|
| H1 | Does each specialist give higher scores to images with its illness than to healthy images? | Same scores (ROC-AUC = 0.5). | Mann–Whitney U, one-sided, 18 tests, Holm. |
| H2 | Is the warning rate of a combination above the alert rate of the same specialists on healthy images? | The two rates are equal. | Exact binomial test for each combination, one-sided, Holm. Wilcoxon signed-rank test on the 143 pairs of rates. |
| H3 | Does the warning rate change with the number of illnesses? | The rate is the same for all cardinalities. | Chi-square test of independence. Two-proportion z-tests between neighbours, Holm. |
| H4 | Is the recall of an illness different in groups and alone? | The two recalls are equal. | Fisher's exact test for each illness and each dataset, two-sided, Holm. |

Reasons for these tests:

* Mann–Whitney U compares ranks. It does not assume a normal distribution of the scores. Its statistic gives the ROC-AUC directly.
* The binomial test and Fisher's exact test are exact for small counts. Some combinations have only 2 to 30 test images.
* H2 and H4 compare images of the same dataset. The specialists give many more alerts on CheXpert images than on NIH images. Thus, a comparison of two groups with different NIH and CheXpert shares measures the dataset and not the illness.
* H2: the healthy alert rate is calculated for each dataset, then weighted with the NIH and CheXpert shares of the combination. It is the healthy-control alert rate of Notebook 2.
* H4: one comparison for each illness and each dataset, with 10 or more solo images and 10 or more group images.
* The Wilcoxon signed-rank test uses each combination one time. It does not assume a normal distribution of the differences.
* The chi-square test is the standard test for a table of counts with more than 2 rows.

## 6. Results

| # | Decision | Result |
|---|---|---|
| H1 | H0 rejected for 18 of 18 specialists. | ROC-AUC (solo images against healthy images) from 0.70 to 0.96. |
| H2 | H0 rejected for 119 of 143 combinations. Wilcoxon: p = 1.6 × 10⁻²⁵. | The warning rate is above the healthy alert rate in all 143 combinations. Median lift: 50 points. The 24 combinations that are not significant have 2 to 37 images. |
| H3 | H0 rejected: χ² = 319, 3 degrees of freedom, p = 9 × 10⁻⁶⁹. | 93.4% for Pairs, 98.9% for Trios, 99.8% for Quads. Cramér's V = 0.13 (small effect). |
| H3b (full detection) | H0 rejected: χ² = 60, p = 7 × 10⁻¹³. | 67.3% for Pairs, 67.0% for Trios, 58.2% for Quads, 42.6% for 5+. Cramér's V = 0.06 (small effect). |
| H4 | H0 rejected for 9 of 25 comparisons (17 illnesses). | Higher recall in groups (8): *Lung Opacity* (+15 points on NIH, +13 on CheXpert), *Pneumonia* on NIH (+27), *Pleural Thickening* on NIH (+17), *Emphysema* on NIH (+17), *Consolidation* on CheXpert (+10), *Pleural Effusion* on CheXpert (+6) and *Edema* on CheXpert (+5). Lower recall in groups (1): *Enlarged Cardiomediastinum* on CheXpert (−13). No significant change (16). |

## 7. Limitations

* A significant test does not mean a useful system. In warning mode, one or more of the 18 specialists give an alert on 73.7% of healthy images (Notebook 2).
* The tests assume independent images, but one patient can have many images. With one random image for each patient (6,203 images), H3 gives the same conclusion for the warning rate in 30 of 30 random selections. For the full detection rate, the result is significant in 23 of 30 selections only. The notebook does this check for H3 only.
* H1 uses the two datasets together. Thus, a part of its ROC-AUC can come from the dataset. The decision (18 of 18) does not change.
* The 143 combinations of H2 use the same specialists and the same healthy images. They are not independent. Thus, the Wilcoxon p-value is too small.
* For rare illnesses, "no significant change" means that the test cannot conclude. Example: *Fibrosis* has 46 group images.
* H4 measures a difference. It does not give the cause. The specialists trained on multi-illness images too, and some illnesses occur together.
* The tests use warning mode only.
