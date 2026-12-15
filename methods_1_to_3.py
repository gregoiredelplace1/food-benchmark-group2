"""Methods 1-3: Gemini alone, or Gemini + a ridge head on frozen Qwen features for weight and carbs.

    python methods_1_to_3.py choose                                        # pick gemini/A/B on the 583 held-out meals
    MODEL=gemini-3.5-flash-lite python methods_1_to_3.py gemini            # method 1
    MODEL=gemini-3.8-flash python methods_1_to_3.py gemini                 # method 2
    MODEL=gemini-3.8-flash WEIGHT=A CARBS=A python methods_1_to_3.py head  # method 3

WEIGHT / CARBS: gemini = Gemini alone, A = mean of Gemini and head, B = head alone.
"""
import os
import sys

import numpy as np

import common as C
from foodlab.scoring import Scorer

MODE = sys.argv[1] if len(sys.argv) > 1 else "choose"
MODEL = os.environ.get("MODEL", C.FLASH_LITE)
WEIGHT, CARBS = os.environ.get("WEIGHT", "A"), os.environ.get("CARBS", "A")
PARALLEL = int(os.environ.get("PARALLEL", 8))
b = C.bench

if MODE == "choose":
    scorer = Scorer(b)
    fit_ids, ids = list(b.fit_ids), list(b.heldout_ids)
    print("%s, prompt %s | %d local held-out meals (head trained on the other %d)\n"
          % (MODEL, C.PROMPT, len(ids), len(fit_ids)), flush=True)
    foods, g_carbs = C.ask_gemini(MODEL, [b.image(m) for m in ids], parallel=PARALLEL)
    h_weight, h_carbs = C.ridge_head(fit_ids, C.features("qwen", fit_ids), C.features("qwen", ids))
    true_carbs = b.meals.loc[ids, "carb_g"].values.astype(float)
    src = np.array([b.source(m) for m in ids])
    results = {}
    for choice, label in [("gemini", "Gemini alone"), ("A", "A: mean of Gemini and head"), ("B", "B: head alone")]:
        preds, carbs = C.combine(foods, g_carbs, h_weight, h_carbs, choice, choice)
        print(label)
        for s_name, sel in [("all", src == src), ("cafeteria", src == "n5k"), ("home", src == "january")]:
            s = scorer.score({m: p for m, p, k in zip(ids, preds, sel) if k})
            e = carbs[sel] - true_carbs[sel]
            print("  %-10s n=%3d | ingr F1 %.3f | weight wMAPE %5.1f %% (bias %+6.1f g) | carbs MAE %5.2f g (bias %+5.1f)"
                  % (s_name, sel.sum(), s["ingredient_f1"], s["weight_wmape"], s["weight_bias_g"],
                     np.abs(e).mean(), e.mean()))
            if s_name == "all":
                results[choice] = (s["weight_wmape"], np.abs(e).mean())
    best_w = min(results, key=lambda v: results[v][0])
    best_c = min(results, key=lambda v: results[v][1])
    print("\nWeight: best = %s (%s)" % (best_w, ", ".join("%s %.1f %%" % (v, r[0]) for v, r in results.items())))
    print("Carbs:  best = %s (%s)" % (best_c, ", ".join("%s %.2f g" % (v, r[1]) for v, r in results.items())))
    print("\n-> WEIGHT=%s CARBS=%s python methods_1_to_3.py head" % (best_w, best_c))

elif MODE in ("gemini", "head"):
    val_ids, val_img, test_ids, test_img = C.validation_and_test()
    print("%s, prompt %s | %d validation + %d test photos" % (MODEL, C.PROMPT, len(val_ids), len(test_ids)), flush=True)
    val_foods, val_carbs = C.ask_gemini(MODEL, val_img, parallel=PARALLEL)
    test_foods, test_carbs = C.ask_gemini(MODEL, test_img, parallel=PARALLEL)
    name = "gemini_%s" % C.short_name(MODEL)
    if MODE == "head":                                     # head trained on all 2,923 training meals
        fit_ids = list(b.meals.index)
        X_fit = C.features("qwen", fit_ids)
        val_foods, val_carbs = C.combine(val_foods, val_carbs, *C.ridge_head(fit_ids, X_fit, C.features("qwen-val", val_ids)),
                                         WEIGHT, CARBS)
        test_foods, test_carbs = C.combine(test_foods, test_carbs,
                                           *C.ridge_head(fit_ids, X_fit, C.features("qwen-test", test_ids)), WEIGHT, CARBS)
        name += "_head_weight%s_carbs%s" % (WEIGHT, CARBS)
    C.write_submission(name, val_ids + test_ids, val_foods + test_foods, list(val_carbs) + list(test_carbs))

else:
    sys.exit("mode: choose | gemini | head")
