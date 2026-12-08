# Black-Box Disentanglement of Base Pretraining BPB from RL Post-Training Sharpening

**Can a strictly black-box (sample-only, zero-logprob) estimator separate true base pretraining bits-per-byte (BPB) from RL/reasoning post-training sharpening using only sampled text across controllable API temperatures?**

[![Paper PDF](https://img.shields.io/badge/Paper-paper%2Fmain.pdf-b31b1b)](paper/main.pdf)
[![Interactive Blog](https://img.shields.io/badge/Interactive%20Blog-blog%2F-0072B2)](blog/)

---

## Headline Findings

Across **13 paired `Base -> SFT -> RL/Reasoning` open-weight checkpoints** spanning **5 model families** and **3 distinct tokenizers** (`Qwen2.5-7B`, `Qwen2.5-1.5B`, `OLMo-2-1124-7B`, `Qwen2.5-3B`, `SmolLM2-1.7B`, plus `DeepSeek-R1-Distill-Qwen-7B/1.5B`) evaluated on a fresh **200-passage, 4-domain corpus** (190,236 UTF-8 bytes; including post-cutoff 2025–2026 Wikinews and Wikipedia articles) and **49,920 black-box sampled completions**:

1. **White-Box Served BPB Fails Under RL/Reasoning Post-Training:** Served BPB correlates weakly and non-significantly with ground-truth Base BPB (**Pearson $r = +0.230$, $p = 0.450$; Spearman $\rho = +0.417$**) due to a mean **$+0.1355$ BPB** post-training alignment tax (up to **$+0.4201$ BPB** on `DeepSeek-R1-Distill-Qwen-1.5B`). `R1-Distill-Qwen-7B` sits on the #1 base model (`0.7305` BPB) yet ranks 12th of 13 by Served BPB (`1.1098`).
2. **Refuting Pure-Temperature Folklore:** Optimizing an oracle scalar temperature $\tau^*$ over exact white-box logits recovers only **0%–30.7%** (mean **14.3%**) of $\Delta\text{BPB}$. Thus **69%–93% of the RL/reasoning BPB tax is non-thermal distribution shift**, not mere inverse-temperature scaling.
3. **Zero-Label Black-Box Sharpening Recovery ($\hat{\beta}$):** The horizontal $\log T$ shift of the multi-temperature Rényi-2 collision entropy curve $H_2(T)$ across $T \in \{0.4, 0.8, 1.2, 1.6\}$ recovers white-box next-token entropy at **$r = -0.806$ ($p = 0.0009$)**, white-box oracle sharpening $\tau^*$ at **$r = +0.796$ ($p = 0.0011$)**, and mean top-1 probability at **$r = +0.827$ ($p = 0.0005$)** — with **zero logprobs and zero training labels**.
4. **2-Factor Black-Box Disentanglement Out-of-Family (LOFO):** Under strict Leave-One-Family-Out cross-validation, naive low-temperature cloze accuracy fails (**$R^2_{\text{LOFO}} = -0.035$, $p = 0.120$**), whereas our 2-factor estimator combining heated continuation recall ($T = 1.2$) and $\hat{\beta}$ recovers true Base BPB with **$R^2_{\text{LOFO}} = +0.512$ (permutation $p = 0.001$), Spearman $\rho = +0.773$ ($p = 0.001$), $\text{MAE} = 0.0193$ BPB** ($4.3\times$ lower error than Served BPB).

---

## Summary Results (Strict Leave-One-Family-Out Cross-Validation)

| Strictly Black-Box Estimator (Zero Logprobs) | LOFO $R^2$ (Base BPB) | Perm $p$ | Spearman $\rho$ (Base) | MAE (BPB) | Within-Family $\sigma$ | Spearman $\rho$ (Served) |
|---|---:|---:|---:|---:|---:|---:|
| (a) Naive Cloze Accuracy ($T = 0.4$) | $-0.0348$ | $0.120$ | $+0.3474$ | $0.0305$ | $0.0083$ | $-0.4011$ |
| (b) Multi-$T$ Collision Entropy ($H_2$ across 4 $T$) | $+0.3048$ | $0.013$ | **$+0.7957$** | $0.0242$ | **$0.0071$** | $-0.1978$ |
| (c) Tail-Diversity & Heated Recall Survival | $+0.2592$ | $0.028$ | $+0.6248$ | $0.0239$ | $0.0145$ | $+0.3297$ |
| **(d) 2-Factor Disentanglement ($q_{\text{heated}} + \hat{\beta}$)** | **$+0.5115$** | **$0.001$** | $+0.7733$ | **$0.0193$** | $0.0135$ | $+0.3187$ |

---

## Key Visualizations

![Main Disentanglement Result](figures/fig1_main_disentanglement.png)
![Multi-Temperature Collision & Sharpening](figures/fig2_collision_sharpening.png)
![Thermal vs Non-Thermal Alignment Tax](figures/fig3_thermal_decomposition.png)
![Temperature Ablation & Pareto Frontier](figures/fig4_temperature_ablation_tradeoff.png)

---

## Repository Structure

- `src/models.py` — Registry of all 13 ungated paired checkpoints across 5 families & 3 tokenizers.
- `src/build_corpus.py` & `src/corpus_data.json` — Frozen 200-passage fresh corpus (News 2025–26, Wikipedia 2025–26, Literature, Code) and 60 black-box continuation probes.
- `modal_run.py` — Ephemeral Modal A100-40GB GPU runner (white-box BPB, 10-point oracle $\tau$ grid, and 4-temperature black-box sampling).
- `src/analyze.py` — Strictly black-box feature extraction, 4 estimators, LOFO cross-validation, 10,000-resample bootstrap CIs, and 3 controls (thermal decomposition, 1,000-permutation null test, per-domain audit).
- `src/make_figures.py` & `figures/` — 4 publication-grade 300 DPI PNG + SVG figures.
- `results/` — Raw per-model JSONs (`results/raw/`), `model_metrics.csv`, `model_predictions.csv`, and `summary.json`.
- `paper/main.tex` & `paper/main.pdf` — Complete compiled 7-page LaTeX paper with BibTeX references.
- `blog/` — Interactive Vite + React + Tailwind + Recharts research blog (Vercel-ready; deploy from repo root or set Root Directory to `blog`).

## Reproduction

```bash
pip install -r requirements.txt

# 1. Run white-box BPB + black-box multi-temperature sampling on Modal A100-40GB (ephemeral)
modal run modal_run.py

# 2. Run statistical analysis, LOFO validation, and all 3 controls
python3 src/analyze.py

# 3. Regenerate 300 DPI PNG + SVG figures
python3 src/make_figures.py

# 4. Build interactive research blog
cd blog && npm install && npm run build

# 5. Compile LaTeX paper
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```
