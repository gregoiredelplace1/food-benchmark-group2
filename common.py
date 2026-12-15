"""Shared code: paths, Gemini calls, frozen Qwen3-VL-2B features, the ridge head and submission files."""
import json
import os
import re
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from foodlab.data import Benchmark
from foodlab.features import load_features
from foodlab.scoring import parse_ingredients
from foodlab.vlm import load_vlm
from prompts import PROMPTS

ROOT = os.path.dirname(os.path.abspath(__file__))
TEST_DIR = os.environ.get("CLASS_TEST_DIR", os.path.join(ROOT, "class_test"))   # class test photos (not in the repo)
SUBMISSIONS = os.path.join(ROOT, "outputs", "submissions")
EXPERIMENTS = os.path.join(ROOT, "outputs", "experiments")

FLASH_LITE, FLASH = "gemini-3.5-flash-lite", "gemini-3.8-flash"
PROMPT = "gepa_it11"                              # the GEPA prompt, used by all four methods
LAYERS = ["llm_L07_img", "vision_L23"]            # Qwen3-VL-2B layers used by every head
RIDGE_ALPHAS = [100, 300, 1000, 3000, 10000, 30000]

bench = Benchmark()


def short_name(model):
    return model.replace("gemini-", "")


def set_token_margin(model):
    """3.8 Flash and Gemini 4 think before answering, and the thinking counts in the token limit."""
    if "flash-lite" not in model:
        os.environ.setdefault("GEMINI_TOKEN_MARGIN", "8000")


# Gemini
def total_carbs(text):
    """Total carbohydrates of an answer: sum of carbs_g, or of grams x carbs_per_100g / 100."""
    t = re.sub(r"```(?:json)?", "", text)
    try:
        obj = json.loads(t[t.index("{"):t.rindex("}") + 1])
    except ValueError:
        obj = None
    if isinstance(obj, dict):
        total = 0.0
        for v in obj.values():
            if isinstance(v, dict):
                grams = float(v.get("grams", 0) or 0)
                if "carbs_per_100g" in v:
                    total += grams * float(v["carbs_per_100g"] or 0) / 100
                else:
                    total += float(v.get("carbs_g", 0) or 0)
        return total
    return sum(float(x) for x in re.findall(r'"carbs_g"\s*:\s*(\d+(?:\.\d+)?)', text))


def ask_gemini(model, images, prompt=PROMPT, parallel=8):
    """Ask Gemini about every photo (in parallel, answers cached on disk).
    Returns the list of {food: grams} and the array of total carbs."""
    set_token_margin(model)
    vlm = load_vlm(model, min_seconds_between_calls=0)
    text = PROMPTS[prompt] if prompt in PROMPTS else prompt

    def one(path):
        try:
            answer = vlm.ask(path, text)
        except Exception as e:
            print("  failed %s: %s" % (os.path.basename(path), str(e)[:120]), flush=True)
            return None
        foods = parse_ingredients(answer)
        return (foods, total_carbs(answer)) if foods else None

    res = []
    with ThreadPoolExecutor(parallel) as ex:
        for i, r in enumerate(ex.map(one, images), 1):
            res.append(r)
            if i % 25 == 0 or i == len(images):
                print("  %d/%d photos" % (i, len(images)), flush=True)
    failed = sum(r is None for r in res)
    if failed:
        sys.exit("%d photos without a readable answer: run again (the answers obtained so far are cached)." % failed)
    return [r[0] for r in res], np.array([r[1] for r in res])


# frozen features + ridge head
def features(name, ids):
    """Frozen Qwen3-VL-2B features (cache/features/<name>.npz) of the given meals, LAYERS concatenated."""
    ids_f, F = load_features(name)
    pos = {m: i for i, m in enumerate(ids_f)}
    return np.concatenate([F[c][[pos[m] for m in ids]] for c in LAYERS], axis=1)


def ridge_head(fit_ids, X_fit, X_pred):
    """Ridge regression on log(1 + target) -> (total weight in g, carbs in g) for X_pred."""
    out = {}
    for col in ["total_mass_g", "carb_g"]:
        y = np.log1p(bench.meals.loc[fit_ids, col].values.astype(float))
        model = make_pipeline(StandardScaler(), RidgeCV(alphas=RIDGE_ALPHAS))
        out[col] = np.expm1(model.fit(X_fit, y).predict(X_pred))
    return out["total_mass_g"], out["carb_g"]


def combine(foods, g_carbs, h_weight, h_carbs, weight_choice, carb_choice):
    """Gemini + head. For weight and for carbs: "gemini" (alone), "A" (mean of both) or "B" (head alone).
    The grams of each food are rescaled so that they add up to the chosen total weight."""
    preds, carbs = [], []
    for f, gc, hw, hc in zip(foods, g_carbs, h_weight, h_carbs):
        gw = max(sum(f.values()), 1.0)
        weight = {"gemini": gw, "A": (gw + hw) / 2, "B": hw}[weight_choice]
        preds.append({n: round(float(g * weight / gw), 1) for n, g in f.items()})
        carbs.append(float(max({"gemini": gc, "A": (gc + hc) / 2, "B": hc}[carb_choice], 0.0)))
    return preds, np.array(carbs)


# validation / test files
def template():
    return pd.read_csv(os.path.join(TEST_DIR, "validation_and_test_template.csv"))


def validation_and_test():
    """Meal ids and image paths of the 974 validation photos and of the 135 test photos of group 2 (carbs)."""
    tpl = template()
    val_ids = list(tpl[tpl.meal_id.str.startswith("VAL-")].meal_id)
    test_ids = list(tpl[tpl.source == "group2_carb"].meal_id)
    val_img = [os.path.join(bench.dir, "validation", "images", m + ".jpg") for m in val_ids]
    test_img = [os.path.join(TEST_DIR, "test", "images", m + ".jpg") for m in test_ids]
    return val_ids, val_img, test_ids, test_img


def write_submission(name, ids, foods, carbs, base=None):
    """Fill the Codabench template (rows of `ids`; other rows from `base` if given, else left empty)
    -> outputs/submissions/predictions_<name>.csv and submission_<name>.zip."""
    tpl = pd.read_csv(base) if base else template()
    tpl = tpl.astype({"ingredients": object, "carb_g": object})
    rows = {m: (f, c) for m, f, c in zip(ids, foods, carbs)}
    for i, r in tpl.iterrows():
        if r.meal_id in rows:
            tpl.at[i, "ingredients"] = json.dumps(rows[r.meal_id][0])
            tpl.at[i, "carb_g"] = round(float(rows[r.meal_id][1]), 1)
    tpl[["protein_g", "hei_fg"]] = ""
    os.makedirs(SUBMISSIONS, exist_ok=True)
    csv = os.path.join(SUBMISSIONS, "predictions_%s.csv" % name)
    tpl.to_csv(csv, index=False)
    with zipfile.ZipFile(os.path.join(SUBMISSIONS, "submission_%s.zip" % name), "w") as z:
        z.write(csv, "validation_and_test_template.csv")
    print("saved outputs/submissions/submission_%s.zip" % name)
