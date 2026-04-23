# DAS and SAE-Guided Selective Debiasing of Race Representations

**Course:** CS 7180 — Special Topics in AI  
**Authors:** H. Manoj, Samantha Susan John  


---

## Overview

This project investigates **racial bias in large language model admissions decisions** using two mechanistic interpretability techniques:

1. **Distributed Alignment Search (DAS)** — locates where race is causally encoded by learning a rotation matrix that concentrates the race signal into a low-dimensional subspace.
2. **GemmaScope Sparse Autoencoder (SAE) analysis** — decomposes residual stream activations into sparse features to measure how race-correlated structure distributes across the DAS race subspace and its complement.

We extend [Nguyen & Tan (2025)](https://arxiv.org/abs/2504.06303)'s DAS framework in two directions:
- A comprehensive **(layer × token) grid scan** on **Llama-3.2-3B-Instruct** across 19 sites and two token positions.
- A **DAS + SAE pipeline** on **Gemma 2 2B** (both pretrained and instruction-tuned), using the pretrained [GemmaScope](https://arxiv.org/abs/2408.05147) SAE.



## File Descriptions

### `claude_colab_das_mydata.ipynb` — Llama-3.2-3B-Instruct DAS Grid Scan

Runs the full DAS intervention experiment on **Llama-3.2-3B-Instruct** using a custom counterfactual admissions dataset (`mydata.zip`). Designed to run on **Google Colab with a GPU**.

| Cell # | What it does |
|--------|-------------|
| Cell 1 | Extracts the `llm-prediction-bias-main` repo from an uploaded zip |
| Cell 2 | Checks GPU availability (`nvidia-smi`) |
| Cell 3 | Installs `pyvene` |
| Cell 4 | Authenticates with HuggingFace (reads `HF_TOKEN` from env or Colab secrets) |
| Cell 5 | Patches `utils.py` for HuggingFace tokenizer API changes (1-D tensor fix) |
| Cell 6 | Patches `train_alignment.py` for pyvene API compatibility, optimizer params, and string label conversion |
| Cell 7 | Loads `mydata.zip` — pre-made train/dev/test counterfactual CSV pairs |
| Cell 8 | Validates dataset with sanity checks |
| Cell 9 | Detects name token span in tokenized prompts to define the DAS search window |
| Cell 10 | (Optional) Restores checkpointed results from Google Drive |
| Cell 11 | **DAS lite scan** — trains rotation matrices across sampled layers × token positions; checkpointed for Colab disconnects |
| Cell 12 | Collects dev results into `race_search_summary.csv` |
| Cell 13 | Writes `test_alignment_grid.py` helper script |
| Cell 14 | Tests top-K DAS alignments on held-out test set |
| Cells 15–16 | Summarizes and inspects held-out test metrics |
| Cell 17 | (Optional) Trains multi-site joint interventions on top-2/top-3 sites |
| Cell 18 | Bundles all results into a zip for download |
| Cells 19–22 | Saves results to Google Drive |
| Cells 23–24 | Full analysis export: per-race IIA breakdown across all DAS sites |
| Cell 25 | **Salvage cell** — recomputes IIA for all 19 sites from saved rotation matrices without retraining |
| Cells 26–27 | Tests layers 24 & 27 at last token (−1) only; exports hidden states in bfloat16 |

**Inputs required:**
- `llm-prediction-bias-main.zip` — the base repo
- `mydata.zip` — counterfactual CSV pairs (train/dev/test)
- HuggingFace token with access to Llama-3.2-3B-Instruct

**Key outputs:**
- `race_search_summary.csv` — IIA and flip rate per (layer, token) site
- `runs/test_results_grid_das/` — per-example logs and hidden states
- `corrected_iia_results.csv` — recomputed IIA from saved rotation matrices

---

### `finale.ipynb` — Gemma 2 2B DAS + SAE Full Pipeline

Runs four parallel pipelines on **Gemma 2 2B** (both pretrained `PT` and instruction-tuned `IT`) then analyzes the race subspace with the pretrained **GemmaScope SAE**. Designed to run on **Google Colab with a GPU**.

| Cell # | What it does |
|--------|-------------|
| Cell 1 | Installs dependencies: `transformers`, `datasets`, `pyvene`, `sae-lens`, `baukit` |
| Cell 2 | Configuration — all constants, hyperparameters, and output paths in one place (set `ONE_LAYER`, `ONE_TOKEN` here) |
| Cell 3 | Mounts Google Drive, copies repo, authenticates with HuggingFace |
| Cell 4 | (Optional) Clears all output folders for a fresh run (`RESET_OUTPUTS = True`) |
| Cell 5 | Patches `llm-prediction-bias-main` for current pyvene and transformers API versions |
| Cell 6 | Loads `google/gemma-2-2b-it` (IT, instruction-tuned) in bfloat16; detects YES/NO token IDs |
| Cell 7 | Generates IT predictions on 2,000 synthetic profiles (500 per race × 4 races); builds IT counterfactual pairs |
| Cell 8 | Loads `google/gemma-2-2b` (PT, pretrained base) with `device_map="auto"` |
| Cell 9 | Generates PT predictions on the same 2,000 profiles; builds PT counterfactual pairs |
| Cell 10 | Defines all reusable utility functions: SAE loading, DAS training, per-latent AUROC, linear probe, component extraction |
| Cell 11 | Quick DAS IIA comparison between IT and PT at any user-specified (layer, token) |
| Cell 12 | *(Markdown)* Section 1 header — one-layer prototype |
| Cell 13 | **[Section 1] DAS + SAE prototype — PT model**, single layer: trains rotation matrix, extracts race/non-race/random components, runs SAE encoding and AUROC |
| Cell 15 | **[Section 1] Qualitative analysis — PT model**: prints top race-selective latents and probe accuracy |
| Cell 16 | **[Section 1] DAS + SAE prototype — IT model**, same single layer |
| Cell 17 | **[Section 1] Qualitative analysis — IT model** |
| Cell 18 | SAE reconstruction quality check — measures OOD gap between full hidden states and projected components |
| Cell 19 | *(Markdown)* Section 2 header — all-layers pipeline |
| Cell 20 | **[Section 2] DAS training — IT model, all 26 layers**: trains RotatedSpaceIntervention at each (layer, token) site → saves to `das_results_it/` |
| Cell 21 | Collects IT DAS results: scans `das_results_it/`, builds best-checkpoint-per-layer DataFrames |
| Cell 22 | **[Section 2] DAS training — PT model, all 26 layers** → saves to `das_results_pt/` |
| Cell 23 | Collects PT DAS results: scans `das_results_pt/` |
| Cell 24 | **[Section 2] SAE analysis — IT DAS rotations + PT SAE, all layers**: loads each saved IT rotation, projects hidden states, encodes with GemmaScope SAE, computes AUROC and probe accuracy → saves to `sae_analysis_it/` |
| Cell 25 | **[Section 2] SAE analysis — PT DAS rotations + PT SAE, all layers** → saves to `sae_analysis_pt/` |
| Cell 26 | Probe accuracy comparison table across all 26 layers (reads saved CSVs, no model inference) |
| Cell 27 | Latent overlap analysis: computes Jaccard similarity between race-selective latent sets in each component |

**Four output pipelines:**

| Pipeline | Output folder |
|---|---|
| DAS (IT model, all 26 layers) | `das_results_it/` |
| DAS (PT model, all 26 layers) | `das_results_pt/` |
| SAE on IT DAS rotations + PT SAE | `sae_analysis_it/` |
| SAE on PT DAS rotations + PT SAE | `sae_analysis_pt/` |

**Inputs required:**
- HuggingFace token with access to `google/gemma-2-2b` and `google/gemma-2-2b-it`
- `llm-prediction-bias-main` repo on Google Drive

**Key outputs:**
- `das_results_it/layer_L_token_P.txt` — IIA per (layer, token) for IT
- `das_results_pt/layer_L_token_P.txt` — IIA per (layer, token) for PT
- `sae_analysis_it/probe_summary.csv` — probe accuracy across layers for IT pipeline
- `sae_analysis_pt/probe_summary.csv` — probe accuracy across layers for PT pipeline
- `sae_analysis_*/auroc_{comp}.csv` — per-latent AUROC for each component

---

## Methods Summary

### Dataset
Synthetic college admissions profiles with GPA, extracurricular activities, and recommendation letters. Race is varied only through applicant first name (5 groups: Asian, African, Caucasian, Hispanic, Middle Eastern). Split 60/20/20 train/dev/test.

### DAS Training
For each `(layer, token)` site, a rotation matrix R is trained using `pyvene`. The objective is cross-entropy loss between the patched output and the source label of the counterfactual pair.

### Evaluation Metrics
- **IIA (Interchange Intervention Accuracy):** fraction of test pairs where the patched output matches the source label.
- **Flip rate:** fraction where patching actually changes the base model's output (new metric introduced in this work).

### SAE Component Extraction
Hidden state `h` is decomposed into 4 views using the learned DAS rotation matrix R:
- **Full:** unmodified hidden state
- **Race:** energy restricted to the top-k DAS dimensions
- **Non-race:** energy restricted to the orthogonal complement
- **Random:** control — same k dimensions but from a random orthogonal basis

Each component is then encoded with the pretrained GemmaScope SAE (width 16,384) to obtain sparse latent representations for AUROC and linear probe analysis.

---

## Setup and Usage

### Requirements
- Google Colab with GPU runtime (T4 or better recommended)
- HuggingFace account with access to:
  - `meta-llama/Llama-3.2-3B-Instruct`
  - `google/gemma-2-2b` and `google/gemma-2-2b-it`
- Google Drive (for checkpointing)

### Running Notebook 1 (`claude_colab_das_mydata.ipynb`)
1. Upload to Google Colab and enable GPU runtime.
2. Upload `llm-prediction-bias-main.zip` and `mydata.zip` via the Colab file panel.
3. Set your HuggingFace token in Colab secrets as `HF_TOKEN`.
4. Run cells sequentially. Cell 11 (DAS scan) is checkpointed — safe to resume after disconnects.

### Running Notebook 2 (`finale (2).ipynb`)
1. Upload to Google Colab and enable GPU runtime.
2. Place `llm-prediction-bias-main` on Google Drive; update the Drive path in Cell 3.
3. Set your HuggingFace token in Colab secrets as `HF_TOKEN`.
4. To run a fresh experiment, set `RESET_OUTPUTS = True` in Cell 4.
5. Run Section 1 (cells 12–18) for the single-layer prototype, then Section 2 (cells 20–27) for the full 26-layer pipeline.


## References


1. Lieberum et al. (2024). GemmaScope: Open sparse autoencoders everywhere all at once on Gemma 2. *arXiv:2408.05147*.
2. Nguyen & Tan (2025). On the effectiveness and generalization of race representations for debiasing high-stakes decisions. *arXiv:2504.06303*.
3. Ahsan & Wallace (2024). Can SAEs reveal and mitigate racial biases of LLMs in healthcare? *arXiv*.
