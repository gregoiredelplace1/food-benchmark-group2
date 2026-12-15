"""Compare prompts x models on the first 100 held-out meals.

    python compare_vlms.py                               # PROMPTS_TO_TEST x MODELS
    python compare_vlms.py handwritten portion           # other prompts
    MODELS=gemini-3.8-flash@low python compare_vlms.py   # @level = thinking level
    python compare_vlms.py models                        # list the Gemini models of the account
"""
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

from foodlab.data import Benchmark
from foodlab.kb import FoodDB
from foodlab.scoring import Scorer, parse_ingredients
from foodlab.vlm import load_vlm
from prompts import PROMPTS

MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen", "gemini-4-neon"]
PROMPTS_TO_TEST = ["handwritten", "gepa_it11"]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "experiments", "vlm_comparison.csv")
ARGS = sys.argv[1:]

if ARGS[:1] == ["models"]:
    from google import genai
    client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    for m in client.models.list():
        if "gemini" in m.name and "generateContent" in (m.supported_actions or []):
            print(f"{m.name.removeprefix('models/'):45s} {m.display_name or ''}")
    sys.exit()

models = [m.strip() for m in os.environ["MODELS"].split(",")] if os.environ.get("MODELS") else MODELS
prompts = ARGS or PROMPTS_TO_TEST
unknown = [p for p in prompts if p not in PROMPTS]
if unknown:
    sys.exit(f"unknown prompts: {unknown} (available: {', '.join(PROMPTS)})")

bench = Benchmark()
scorer = Scorer(bench)
db = FoodDB()
MEALS = bench.heldout_ids[:int(os.environ.get("N_MEALS", 100))]
PARALLEL = int(os.environ.get("PARALLEL", 8))
print(f"{len(MEALS)} meals | models: {', '.join(models)} | prompts: {', '.join(prompts)}\n", flush=True)


def direct_carbs(text):
    v = re.findall(r'"carbs_g"\s*:\s*(\d+(?:\.\d+)?)', text)
    return sum(float(x) for x in v) if v else np.nan


rows = []
for model in models:
    name, _, thinking = model.partition("@")
    gemini = name.startswith("gemini")
    os.environ["GEMINI_THINKING"] = thinking
    if gemini:            # thinking models count their thinking in the token limit: without a margin the JSON is cut
        os.environ["GEMINI_TOKEN_MARGIN"] = "600" if "lite" in model else "8000"
    try:
        vlm = load_vlm(name, **({"min_seconds_between_calls": 0 if PARALLEL > 1 else 1} if gemini else {}))
    except Exception as e:
        print(f"!! {model}: cannot load the model ({str(e)[:200]})\n", flush=True)
        continue

    for prompt in prompts:
        preds, carbs, t0 = {}, {}, time.time()
        try:
            with ThreadPoolExecutor(PARALLEL if gemini else 1) as ex:
                kw = {} if gemini else {"max_new_tokens": 700}       # local models write indented, longer JSON
                futures = {ex.submit(vlm.ask, bench.image(m), PROMPTS[prompt], **kw): m for m in MEALS}
                for i, f in enumerate(as_completed(futures), 1):
                    m = futures[f]
                    text = f.result()
                    preds[m], carbs[m] = parse_ingredients(text), direct_carbs(text)
                    if i % 10 == 0:
                        print(f"  {model} / {prompt}: {i}/{len(MEALS)}  ({time.time() - t0:.0f} s)", flush=True)
        except Exception as e:                                 # wrong model name, billing, quota...
            print(f"!! {model} / {prompt}: stopped after {len(preds)} meals ({str(e)[:200]})\n", flush=True)
            continue

        s = scorer.score(preds)
        usda = np.mean([abs((db.nutrients(p)[1]["carb_g"] if p else 0) - bench.meals.at[m, "carb_g"])
                        for m, p in preds.items()])
        r = {"model": model, "prompt": prompt,
             "meal_score": round(float(np.mean([scorer.meal_score(m, p) for m, p in preds.items()])), 3),
             "ingr_f1": round(s["ingredient_f1"], 3), "group_f1": round(s["group_f1"], 3),
             "weight_wmape": round(s["weight_wmape"], 1), "weight_bias_g": round(s["weight_bias_g"]),
             "missed": s["missed"], "invented": s["hallucinated"], "carbs_mae_usda_g": round(float(usda), 1),
             "carbs_mae_direct_g": round(float(np.nanmean([abs(carbs[m] - bench.meals.at[m, "carb_g"])
                                                           for m in preds])), 1),
             "unreadable": sum(not p for p in preds.values()), "seconds": round(time.time() - t0)}
        rows.append(r)
        print(f"{model} / {prompt}: meal score {r['meal_score']:.3f} | ingr F1 {r['ingr_f1']:.3f} | "
              f"group F1 {r['group_f1']:.3f} | weight {r['weight_wmape']:.1f} % (bias {r['weight_bias_g']:+} g) | "
              f"missed {r['missed']} invented {r['invented']} | carbs USDA {r['carbs_mae_usda_g']:.1f} g, "
              f"direct {r['carbs_mae_direct_g']:.1f} g | unreadable {r['unreadable']}/{len(MEALS)}\n", flush=True)

if rows:
    df = pd.DataFrame(rows).sort_values("meal_score", ascending=False)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df.to_csv(OUT, index=False)
    print("=" * 40, "SUMMARY (best first)", "=" * 40)
    print(df.to_string(index=False))
    print("\n-> outputs/experiments/vlm_comparison.csv")
