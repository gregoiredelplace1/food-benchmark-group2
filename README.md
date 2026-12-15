# Food Image Benchmark: ingredients, grams and carbohydrates (group 2)

Group project of *Developing Digital Biomarkers* (363-1163-00L), ETH Zurich, Fall 2026: the course Food Image
Benchmark on Codabench. Task 1: from one meal photo, list the ingredients and their grams. Task 2 (group 2):
estimate the meal's carbohydrates (MAE in g). This repository contains the code of the *Methods & model performance*
part: four methods, each applied unchanged to the validation set (974 photos) and to the test set of group 2
(135 ScaleSnap home photos).

## Results (Codabench)

| # | Method | Val. food-group F1 | Val. ingredient F1 | Val. weight wMAPE | Val. carbs MAE | Test food-group F1 | Test ingredient F1 | Test weight wMAPE | Test carbs MAE |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Gemini 3.5 Flash-Lite alone | 0.742 | 0.605 | 32.6 % | 9.65 g | **0.721** | 0.611 | 18.8 % | 18.35 g |
| 2 | Gemini 3.8 Flash alone | 0.755 | 0.622 | 28.5 % | 7.76 g | 0.699 | **0.629** | **14.9 %** | **17.83 g** |
| 3 | 3.8 Flash + ridge head on frozen Qwen3-VL-2B features (mean for weight and carbs) | 0.755 | 0.622 | 21.5 % | **6.36 g** | 0.699 | **0.629** | 21.5 % | 20.78 g |
| 4 | Routing: MLP head (cafeteria photos) / Flash-Lite (home photos); weight from the ridge head; carbs = mean of heads and Flash-Lite | **0.844** | **0.779** | **20.7 %** | 6.48 g | **0.721** | 0.611 | 32.9 % | 20.19 g |
| | *No-skill baseline (leaderboard reference)* | 0.27 | 0.19 | 49.8 % | 13.7 g | | | | |
| | *NutriLens (leaderboard reference)* | 0.70 | 0.52 | 29.5 % | 7.9 g | | | | |

All four methods use the same prompt, found by prompt optimisation (GEPA, `gepa_it11` in [prompts.py](prompts.py)).
Every choice (prompt, averaging rule, thresholds) was made on 583 held-out training meals (453 cafeteria +
130 home photos), the only photos with known answers: validation and test labels are hidden. Once the choices were
made, the heads were retrained on all 2,923 training meals for the Codabench submissions. Nothing was tuned on test.
Raw scores: [outputs/experiments/codabench_results.csv](outputs/experiments/codabench_results.csv).

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate      # Python 3.10 to 3.12
pip install -r requirements.txt
export GEMINI_API_KEY="..."                              # only for Gemini answers that are not cached yet
```

Data (not in this repository):

| Path | What | How to get it |
|---|---|---|
| `food_benchmark/` | course benchmark (training + validation photos) | unzip `food_benchmark.zip` here, or set `FOOD_DATA` |
| `class_test/` | class test photos and `validation_and_test_template.csv` | course page; or set `CLASS_TEST_DIR` |
| `cache/features/qwen.npz` | frozen Qwen3-VL-2B features of the training meals | shipped with the course workshop, or `python extract_features.py train` |

Every model answer is cached in `cache/calls/` (keyed on model, prompt text and image), so a call is never paid
twice and a rerun replays for free. `WORKSHOP_CACHE_ONLY=1` forbids any new call.

## Reproduce

Run everything from the repository root.

```bash
# 0. frozen features (local, free)
python extract_features.py val                         # -> cache/features/qwen-val.npz
python extract_features.py test                        # -> cache/features/qwen-test.npz

# 1. prompt optimisation and model comparison (100 local held-out meals)
python gepa_prompt_optimization.py                     # GEPA with memory (Flash-Lite task, Gemini 4 Neon rewriter)
python compare_vlms.py                                 # prompts x Gemini models

# 2. the four methods -> outputs/submissions/*.zip (validation + test group 2, ready for Codabench)
python methods_1_to_3.py choose                        # gemini / A / B choice on the 583 held-out meals
MODEL=gemini-3.5-flash-lite python methods_1_to_3.py gemini              # method 1
MODEL=gemini-3.8-flash python methods_1_to_3.py gemini                   # method 2
MODEL=gemini-3.8-flash WEIGHT=A CARBS=A python methods_1_to_3.py head    # method 3
python method_4_routing.py local                       # method 4 on the 583 held-out meals
python method_4_routing.py submit                      # method 4
```

## Files

| File | Role |
|---|---|
| [common.py](common.py) | shared code: paths, parallel Gemini calls, Qwen features, ridge head, submission files |
| [prompts.py](prompts.py) | every prompt used, word for word (hand-written, GEPA starting prompts, GEPA results) |
| [methods_1_to_3.py](methods_1_to_3.py) | methods 1, 2 (Gemini alone) and 3 (Gemini + ridge head) |
| [method_4_routing.py](method_4_routing.py) | method 4: MLP head / Flash-Lite routing by photo source |
| [gepa_prompt_optimization.py](gepa_prompt_optimization.py) | reflective prompt optimisation with memory (GEPA-style, no DSPy) |
| [compare_vlms.py](compare_vlms.py) | prompts x vision-language models on the local held-out meals |
| [extract_features.py](extract_features.py) | frozen Qwen3-VL-2B features (course layers `llm_L07_img` + `vision_L23`) |
| [matlab/](matlab/) | figures of the slides |
| [foodlab/](foodlab/), [data/](data/) | course workshop library (data access, scoring with the leaderboard's rules, VLM wrappers with disk cache) and USDA FNDDS tables |
| [outputs/](outputs/) | small results: Codabench scores, GEPA state, local predictions on the 583 held-out meals |

## Models

Gemini 3.5 Flash-Lite (`gemini-3.5-flash-lite`) and Gemini 3.8 Flash (`gemini-3.8-flash`) through the Gemini API
(paid tier, temperature 0); Gemini 4 Neon (`gemini-4-neon`) as the GEPA rewriter; Qwen3-VL-2B-Instruct run locally
for the frozen features. Gemini 3.8 Flash thinks before answering: its token margin is raised to 8,000
(`GEMINI_TOKEN_MARGIN`), otherwise the JSON answer is cut off.

## Data and privacy

No photos, no class test data, no cached model answers and no API key are in this repository. The class test
photos are study data (ScaleSnap, University of St. Gallen / ETH Zurich), to be used only for this course.

## AI use

As stated in our report, we used AI assistants to implement the methods we chose (we had the ideas but limited
coding background), to handle the large amount of data and to make the figures. The method choices, the
evaluation protocol (583 held-out meals, nothing tuned on test) and the interpretation of the results are ours.

## Credits

A large part of this code comes from the course workshop (Session 10) and the benchmark starting kit.
What comes from the course, and what we added:

| From the course | Where it is used here |
|---|---|
| `foodlab/` (all modules: data access, scoring with the leaderboard rules, VLM wrappers with disk cache, feature extraction, heads, food database) | everywhere, copied as is except `foodlab/vlm.py` (see below) |
| `foodlab/kit/` (Codabench scoring code, starting kit) and `data/` (USDA FNDDS tables, workshop splits) | copied as is |
| `MLPHead` in `foodlab/heads.py` (network, loss, AdamW + OneCycle, batch 64) | the MLP of `method_4_routing.py` is the same network, with an extra carbs output, a photo-source input, 5 seeds averaged and one threshold per photo source |
| `RidgeHead` and `to_ingredients` in `foodlab/heads.py` | `ridge_log` and `decode` in `method_4_routing.py` follow them (closed-form ridge with unpenalised intercept; threshold then grams rescaled to the total weight) |
| `extract_vlm` / `save_features` and `scripts/extract_features.py` (frozen Qwen3-VL-2B features, layers `llm_L07_img` + `vision_L23`) | `extract_features.py` calls the same functions, for the validation and test photos too |
| notebook 1, part E2: GEPA with DSPy (`dspy.GEPA`) | the idea of `gepa_prompt_optimization.py`, which we rewrote without DSPy (memory of all tried prompts, Gemini 4 Neon as rewriter, mini-batch then validation acceptance, final check on held-out meals); the `dspy_gepa` starting prompt comes from a DSPy GEPA run |

Our changes to `foodlab/vlm.py`: parallel Gemini calls (shared client), retries on network and quota errors,
the token margin for thinking models (`GEMINI_TOKEN_MARGIN`) and the thinking level (`GEMINI_THINKING`).

Our own code: `methods_1_to_3.py` (Gemini + ridge head combination), the routing of `method_4_routing.py`,
`compare_vlms.py`, the GEPA loop, `common.py` and the prompts in `prompts.py` (except the starting ones above).
GEPA algorithm: Agrawal et al., *GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning*.
