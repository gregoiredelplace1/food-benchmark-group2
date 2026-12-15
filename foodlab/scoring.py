"""Task 1 scoring with the leaderboard's own rules (matching.py, group_mapper.py).

``Scorer.meal``  scores one meal (used as the metric inside the prompt optimiser).
``Scorer.score`` aggregates over meals exactly like leaderboard_score.score_task1.
"""
import json
import os
import re
import sys

from .data import KIT

sys.path.insert(0, KIT)
from matching import normalise, pairs_from_keys   # noqa: E402
from group_mapper import GroupMapper, UNMAPPED    # noqa: E402

UNSCORED = {"deprecated"}


class Scorer:
    def __init__(self, bench):
        self.mapper = GroupMapper(os.path.join(bench.dir, "ground_truth_names.csv"))
        self.truth, self.groups, self.aliases = {}, {}, {}
        for r in bench.components.itertuples():
            m = r.meal_id
            self.truth.setdefault(m, [])
            if r.component in UNSCORED:
                self.truth[m].append(("", float(r.grams)))
                continue
            self.truth[m].append((r.component, float(r.grams)))
            self.groups.setdefault(m, set()).add(r.food_group)
            if isinstance(r.original_name, str) and r.original_name:
                self.aliases.setdefault(m, {}).setdefault(r.component, []).append(r.original_name)

    def meal(self, meal_id, pred):
        """pred: {name: grams}. Returns the per-meal pieces of the leaderboard metrics."""
        pred = [(str(k).strip(), max(float(v), 0.0)) for k, v in (pred or {}).items() if str(k).strip()]
        t_g, p_g = {}, {}
        for n, g in self.truth[meal_id]:
            if n:
                t_g[normalise(n)] = t_g.get(normalise(n), 0.0) + g
        for n, g in pred:
            p_g[normalise(n)] = p_g.get(normalise(n), 0.0) + g
        t_g.pop("", None)
        p_g.pop("", None)
        pairs = pairs_from_keys(list(t_g), list(p_g), self.aliases.get(meal_id))
        tp = len(pairs)
        groups = [self.mapper(n) for n, _ in pred]
        tg, pg = self.groups.get(meal_id, set()), {g for g in groups if g != UNMAPPED}
        mass, hat = sum(g for _, g in self.truth[meal_id]), sum(g for _, g in pred)
        return {
            "ingredient_f1": 1.0 if not t_g and not p_g else 2.0 * tp / (len(t_g) + len(p_g)),
            "group_f1": 1.0 if not tg and not pg else 2.0 * len(tg & pg) / (len(tg) + len(pg)),
            "missed": len(t_g) - tp, "hallucinated": len(p_g) - tp,
            "missed_names": sorted(set(t_g) - {a for a, _ in pairs}),
            "hallucinated_names": sorted(set(p_g) - {b for _, b in pairs}),
            "unmapped": sum(g == UNMAPPED for g in groups),
            "true_g": mass, "pred_g": hat,
            "matched_abs_err": sum(abs(t_g[a] - p_g[b]) for a, b in pairs),
            "matched_true_g": sum(t_g[a] for a, _ in pairs),
        }

    def score(self, preds):
        """preds: {meal_id: {name: grams}}. Leaderboard Task 1 metrics over these meals."""
        rows = [self.meal(m, p) for m, p in preds.items()]
        n = len(rows)
        tot = sum(r["true_g"] for r in rows)
        mt = sum(r["matched_true_g"] for r in rows)
        return {
            "group_f1": round(sum(r["group_f1"] for r in rows) / n, 3),
            "ingredient_f1": round(sum(r["ingredient_f1"] for r in rows) / n, 3),
            "weight_wmape": round(100.0 * sum(abs(r["true_g"] - r["pred_g"]) for r in rows) / tot, 1),
            "weight_bias_g": round(sum(r["pred_g"] - r["true_g"] for r in rows) / n, 1),
            "matched_wmape": round(100.0 * sum(r["matched_abs_err"] for r in rows) / mt, 1) if mt else float("nan"),
            "missed": sum(r["missed"] for r in rows),
            "hallucinated": sum(r["hallucinated"] for r in rows),
            "n_meals": n,
        }

    def meal_score(self, meal_id, pred):
        """One number in [0, 1] per meal, higher is better: the optimiser's objective.

        Mean of ingredient F1, food-group F1 and a weight score (1 - relative error of the
        total weight, floored at 0). It mirrors the three headline leaderboard columns.
        """
        r = self.meal(meal_id, pred)
        w = max(0.0, 1.0 - abs(r["pred_g"] - r["true_g"]) / max(r["true_g"], 1.0))
        return (r["ingredient_f1"] + r["group_f1"] + w) / 3.0

    def feedback(self, meal_id, pred):
        """A sentence describing what was wrong with one answer (read by reflective optimisers)."""
        r = self.meal(meal_id, pred)
        parts = ["True total weight %.0f g, predicted %.0f g (%+.0f %%)."
                 % (r["true_g"], r["pred_g"], 100 * (r["pred_g"] - r["true_g"]) / max(r["true_g"], 1))]
        if r["missed_names"]:
            parts.append("Missed ingredients: %s." % ", ".join(r["missed_names"][:8]))
        if r["hallucinated_names"]:
            parts.append("Listed but not on the plate: %s." % ", ".join(r["hallucinated_names"][:8]))
        return " ".join(parts)


def parse_ingredients(text):
    """Read {name: grams} out of a model answer. Returns {} if nothing usable is found.

    Accepts {"rice": 150, ...}, {"ingredients": {...}} and
    {"ingredients": [{"name": "rice", "grams": 150}, ...]}, with or without ``` fences.
    """
    if isinstance(text, dict):
        obj = text
    else:
        text = re.sub(r"```(?:json)?", "", str(text))
        obj = None
        starts = [i for i, c in enumerate(text) if c == "{"]
        for s in starts:                                   # first balanced {...} that parses
            depth = 0
            for e in range(s, len(text)):
                depth += (text[e] == "{") - (text[e] == "}")
                if depth == 0:
                    try:
                        obj = json.loads(text[s:e + 1])
                    except ValueError:
                        obj = None
                    break
            if isinstance(obj, dict):
                break
        if not isinstance(obj, dict):
            return {}
    for key in ("ingredients", "items", "foods", "components"):
        if key in obj and isinstance(obj[key], (dict, list)):
            obj = obj[key]
            break
    out = {}
    if isinstance(obj, list):
        for it in obj:
            if not isinstance(it, dict):
                continue
            name = it.get("name") or it.get("food") or it.get("ingredient")
            grams = next((it[k] for k in ("grams", "g", "weight_g", "weight", "mass_g") if k in it), None)
            if name is not None and grams is not None:
                obj_g = _num(grams)
                if obj_g is not None:
                    out[str(name)] = out.get(str(name), 0.0) + obj_g
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, dict):
                v = next((v[x] for x in ("grams", "g", "weight_g") if x in v), None)
            g = _num(v)
            if g is not None:
                out[str(k)] = g
    return {k: round(v, 1) for k, v in out.items() if k.strip() and v >= 0}


def _num(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    m = re.search(r"-?\d+(?:\.\d+)?", str(v))
    return float(m.group()) if m else None
