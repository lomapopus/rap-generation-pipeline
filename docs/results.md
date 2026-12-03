# Research results

The research runs used NVIDIA Nemotron Q4_K_M revision `0e5d71f`, llama.cpp `b12676`, and an artist classifier combining word and bigram TF-IDF with frozen FRIDA embeddings and logistic regression. The aggregate numbers below summarize those historical runs.

## Reproducibility on CPU

Two independent private Kaggle sessions ran the same shared LoRA, prompts, reference verses and seeds. Each run generated four attempts for each of three target artists. The experiment compared all 12 texts by target artist and seed.

| Comparison | Result |
|---|---:|
| Exact text matches | 12 / 12 |
| Identical per-candidate score file | Yes |
| Identical selection | Yes |
| Exact text matches against a separate run with a different seed range | 0 / 12 |

## Shared and individual adapters

The paired study used 30 prompts, with 10 per target artist. Both arms used matching references and seeds. All 60 generated verses entered the classifier comparison.

| Measure | Shared LoRA | Individual LoRA |
|---|---:|---:|
| Target-class agreement | 13 / 30 | 23 / 30 |
| Mean automatic end-rhyme score | 0.034 | 0.011 |

One blinded reviewer assessed the first 12 pairs. For style the reviewer preferred the individual adapter in six pairs and the shared adapter in four, with one tie and one pair where neither was preferred. Coherence favored the shared adapter in seven and the individual adapter in five. The sample and single-reviewer design limit conclusions about human preference.
