# Outdated results (ReLU version) — do not use

This folder keeps the first version of the Notebook 2 results, for the record only.

**Why it is outdated.** The first version of `specialist_utils.py` rebuilt the specialists with ReLU activations and with
the metadata features of the hand-off note. The training notebook (`carolina/SINGLE.ipynb`) uses SiLU activations and
different metadata features. The checkpoints loaded without error because activations have no weights, but the
probabilities were wrong. The error was fixed on 15 December 2026 and everything was run again.

**What is here.**

| Item | Content |
|---|---|
| `outputs/nb2/` | Validation split, GPU run of 25 November 2026. |
| `outputs/nb2_cpu/` | Validation split, CPU run of 25 November 2026. |
| `outputs/nb2_test_split/` | Test split, CPU run of 26 November 2026. |
| `outputs/*/architecture_check.csv`, `architecture_choice.json` | The old "ReLU or no ReLU" check. It did not test SiLU. |
| `02_*.ipynb`, `02_*.md` | The executed notebooks and the document of that version. |

**Where the current results are.** `../outputs/nb2/` (validation split), `../outputs/nb2_test_split/` (test split) and
`../outputs/nb3_hypothesis_tests/` (hypothesis tests).

**Do not quote these numbers** (for example "76% warning rate for Pairs" or "36% of healthy X-rays flagged"). The current
values are in `../02_single_specialists_on_multilabel_groups.md`.
