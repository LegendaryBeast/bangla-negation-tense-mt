# Negation and Tense in Low-Bit English to Bangla Machine Translation

Evaluation data, human judgments, model outputs and code for the paper:

> **Contrastive Calibration for Negation and Tense Preservation in Low-Bit English to Bangla Machine Translation**
> Tanzim Hasan Prappo, Nahid Gazi, Md. Shymon Islam and M. Shahidur Rahman
> Department of Computer Science and Engineering, Shahjalal University of Science and Technology, Sylhet, Bangladesh

A translation model can be made smaller by storing its weights in fewer bits, but the smaller model may drop a negation or change the tense. We compress NLLB-200-distilled-600M to 4 and 3 bits with several methods and count these errors by hand.

## Main results at 3 bits

| Method | CSER, templates (%) | CSER, natural (%) | chrF++, templates | chrF++, natural |
|---|---|---|---|---|
| R: plain rounding | 20.7 | 38.5 | 50.9 | 31.4 |
| **Q: GPTQ** | **8.6** | **10.3** | 55.6 | **49.2** |
| O: distillation on correct sentences | 19.5 | 24.8 | 55.3 | 45.2 |
| P: distillation on contrast pairs | 17.2 | 27.4 | 55.2 | 45.2 |
| S: P with a mean margin loss | 16.1 | 28.2 | **57.1** | 44.8 |
| G: P with a worst-group margin loss | 17.8 | 31.6 | 55.9 | 45.1 |

CSER (compression-induced semantic error rate) is the share of sentences the full model translates without a meaning error but the compressed model gets wrong in negation or tense. Lower is better. O, P, S and G are means over three seeds.

## Contents

| Folder | What it holds |
|---|---|
| `data/w3/`, `data/w4/` | 136 contrast pairs (64 train, 24 dev, 48 test), the sentences taken from them, and 80 natural sentences. The two folders hold the same sentences; only the settings file differs. |
| `outputs/` | Every translation of every run, with contrast scores and a summary |
| `judgments/` | Human judgments of the translations, the second rater's sample and one correction |
| `results/paired_differences.csv` | Every paired CSER difference per seed, with its 95% family-cluster bootstrap interval and exact McNemar p-value |
| `results/posthoc_differences.csv` | The same for two analyses added later. `margins_kept`: the share of margins kept, on the 45 of 48 test contrasts that the full model ranks correctly. `any_meaning_error`: all meaning errors, each method against GPTQ |
| `maq/` | Code for quantization, calibration, GPTQ and evaluation |
| `configs/`, `tests/` | Settings for each bit width, and tests |
| `analysis/results.py` | Recomputes the main results from the files above |

**Run names.** `s4_seed43_test` means method S, seed 43, test set. The `4` is part of the name at both bit widths; the folder (`w3` or `w4`) gives the bit width. `fp` is the full model.

### Contrast pairs

Each line of `train.jsonl`, `dev.jsonl` and `test.jsonl` holds a sentence and its translation (`x`, `y`), and a contrasting sentence and its translation (`x_alt`, `y_alt`). The two differ in negation (`polarity`) or tense (`time`).

The pairs were selected by automatic screening, not checked one by one by a person, so a few template defects remain. During judgment, a rater marked items with an invalid source or reference, and those items are excluded from the results.

### Judgments

Each row of `judgments/w3_test.csv` and the similar files is one distinct translation. `runs` lists every run that produced it. The error columns hold 1 (error) or 0:

- `polarity_error`: a negation is lost, added or has the wrong scope
- `temporal_error`: the time or order of events changes the meaning
- `other_meaning_error`: another part of the meaning is changed, left out or invented
- `unjudgeable`: the source or reference is invalid

Rater 1, the first author, judged every translation without seeing which method produced it. Rater 2, the second author, judged a sample of 150 without seeing Rater 1's codes. Cohen's kappa is 0.79 for negation or tense errors and 0.81 for any meaning error. On the development set, only the full model and plain rounding were judged.

## Recompute the results

```sh
pip install sacrebleu==2.6.0
python analysis/results.py
```

## Run the experiments

Install PyTorch for your GPU, then the other packages. The paper used Python 3.13, PyTorch 2.11.0 and RTX 4080 GPUs.

```sh
pip install -r requirements.txt
python -m maq.run --config configs/w3.json --data data/w3 --output new_outputs/w3 --variant q4 --split test --seed 42
```

`--variant` is `fp`, `r4`, `q4`, `o4`, `p4`, `s4` or `g4`. For 4 bits, use `configs/w4.json` and `data/w4`. The calibrated methods (O, P, S, G) can give slightly different translations on other GPUs, even with the same seed.

Run the tests with `python -m unittest discover -s tests -t .`. Tests that need the full corpus are skipped.

## Full corpus

This repository holds only the sentences used in the paper. The full template corpus is available from the corresponding author, Tanzim Hasan Prappo, on request.
