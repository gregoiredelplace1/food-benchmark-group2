"""Small display helpers for the notebooks."""
import contextlib
import json
import os

import pandas as pd
from PIL import Image

from .data import ROOT

OUT = os.path.join(ROOT, "outputs")
COLS = ["group_f1", "ingredient_f1", "weight_wmape", "weight_bias_g", "missed", "hallucinated"]


@contextlib.contextmanager
def quiet():
    """Hide the progress bars and log lines of a long-running call."""
    with open(os.devnull, "w") as null, contextlib.redirect_stdout(null), contextlib.redirect_stderr(null):
        yield


def show_meal(bench, meal_id, answers=None, max_side=320, top=8):
    """The photo of one meal next to its true ingredients and any number of predictions.

    answers: {label: {name: grams}}
    """
    from IPython.display import display
    img = Image.open(bench.image(meal_id)).convert("RGB")
    img.thumbnail((max_side, max_side))
    display(img)
    cols = {"truth": bench.truth(meal_id), **(answers or {})}
    rows = []
    for label, d in cols.items():
        items = sorted(d.items(), key=lambda kv: -kv[1])
        text = ", ".join("%s %g" % (k, round(v)) for k, v in items[:top]) + (" ..." if len(items) > top else "")
        rows.append({"": label, "items": len(d), "total g": round(sum(d.values())), "ingredients (grams)": text})
    with pd.option_context("display.max_colwidth", 200):
        display(pd.DataFrame(rows).set_index(""))


def compare_meal(bench, scorer, meal_id, pred):
    """Truth and prediction of one meal side by side, matched with the leaderboard's rules.

    pred: {name: grams}. Returns a DataFrame (one row per food) and prints the meal's scores.
    """
    import sys
    from .data import KIT
    sys.path.insert(0, KIT)
    from matching import normalise, pairs_from_keys

    t, p = {}, {}
    for n, g in bench.truth(meal_id).items():
        t[normalise(n)] = t.get(normalise(n), 0.0) + g
    for n, g in (pred or {}).items():
        p[normalise(n)] = p.get(normalise(n), 0.0) + g
    t.pop("", None), p.pop("", None)
    pairs = pairs_from_keys(list(t), list(p), scorer.aliases.get(meal_id))
    rows = [{"truth": a, "true g": t[a], "model": b, "model g": p[b], "diff g": p[b] - t[a]} for a, b in pairs]
    rows += [{"truth": a, "true g": t[a], "model": "— missed"} for a in set(t) - {a for a, _ in pairs}]
    rows += [{"truth": "— invented", "model": b, "model g": p[b]} for b in set(p) - {b for _, b in pairs}]
    df = pd.DataFrame(rows, columns=["truth", "true g", "model", "model g", "diff g"])
    df = df.sort_values(["true g", "model g"], ascending=False, na_position="last").reset_index(drop=True)
    r = scorer.meal(meal_id, pred)
    print("total: true %.0f g, model %.0f g (%+.0f %%) | ingredient F1 %.2f | group F1 %.2f | meal_score %.2f"
          % (r["true_g"], r["pred_g"], 100 * (r["pred_g"] - r["true_g"]) / max(r["true_g"], 1),
             r["ingredient_f1"], r["group_f1"], scorer.meal_score(meal_id, pred)))
    return df.round(0).fillna("")


def table(results, cols=COLS):
    """results: {label: score dict from Scorer.score} -> a DataFrame, one row per method."""
    return pd.DataFrame({k: {c: v[c] for c in cols if c in v} for k, v in results.items()}).T


def save_results(name, results):
    """Keep one notebook's test-set results so the last notebook can compare all methods."""
    os.makedirs(OUT, exist_ok=True)
    json.dump(results, open(os.path.join(OUT, "results_%s.json" % name), "w"), indent=1)


def load_results():
    out = {}
    for f in sorted(os.listdir(OUT)) if os.path.isdir(OUT) else []:
        if f.startswith("results_") and f.endswith(".json"):
            out.update(json.load(open(os.path.join(OUT, f))))
    return out
