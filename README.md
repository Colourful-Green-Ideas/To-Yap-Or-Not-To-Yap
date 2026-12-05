# To Yap or Not to Yap

Quantifying how large language models distribute information across text.

CL3.202 Computational Linguistics 2, Final Project
Renny Sharma (2025114010), Sanyam Asthana (2025114012)

## Overview

This project tests whether LLM-generated text spreads information (surprisal) as evenly as human text, following the Uniform Information Density (UID) hypothesis.

- **Languages:** English, Hindi
- **Genres:** news, encyclopedia, fiction
- **Generators:** Gemma-3-4B and Llama-3.1-8B (base and instruction-tuned)
- **Judges:** BLOOM-3b, mGPT, Kneser-Ney trigram model, and each generator itself
- **Analysis:** UID features, mixed-effects regressions, human-vs-machine classifier

The full results are in the project report.

## Repository Structure

| Path | Description |
|---|---|
| `src/build_corpus.py` | Builds the human corpus from Hugging Face datasets |
| `src/get_hindi_fiction.py` | Scrapes Hindi fiction from Hindi Wikisource |
| `src/clean_corpus.py` | Cleans the corpus and adds the Hindi fiction subset |
| `src/textclean.py` | Shared text cleaning and filtering |
| `src/train_kn.py`, `src/kn.py` | Kneser-Ney trigram model |
| `src/neural.py` | Surprisal from neural language models |
| `src/score_human.ipynb` | Scores human texts (Kaggle) |
| `src/run_gemma.ipynb` | Generation and scoring for Gemma (Kaggle) |
| `src/run_llama.ipynb` | Generation and scoring for Llama (Kaggle/Colab) |
| `src/analyze.py` | Features, regressions and classifier |
| `src/figures.py` | Figures for the report |
| `src/analysis/` | Result tables |
| `src/data-graphs/` | Figures |
| `src/corpus_prompts.tsv` | Cleaned human corpus |
| `archive/` | Earlier scoring scripts |

## Setup

Requires Python 3.13 and [uv](https://github.com/astral-sh/uv).

```
uv sync
cd src
```

## Usage

**1. Build the corpus**

```
uv run build_corpus.py
uv run get_hindi_fiction.py
uv run clean_corpus.py
uv run train_kn.py
```

**2. Generate and score (Kaggle, GPU T4 x2)**

Upload `corpus_prompts.tsv`, `en_kn3.pkl`, `hi_kn3.pkl`, `textclean.py`, `kn.py` and `neural.py` as a Kaggle dataset. Add it as input to `score_human.ipynb`, `run_gemma.ipynb` and `run_llama.ipynb`, and run them.

**3. Analyse**

Place the notebook outputs (`.jsonl` files) in `src/results/`, then run:

```
uv run analyze.py results
uv run figures.py
```

Raw generations and scores are not tracked in git due to their size.