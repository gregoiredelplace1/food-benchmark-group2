"""Codabench scoring program, Food Image Benchmark (course edition). Standard library only.

Layout:
  <input>/res/  the participant's zip, unpacked: ONE csv file (e.g. predictions.csv)
  <input>/ref/  solution_meals.csv, solution_components.csv, ground_truth_names.csv
  <output>/scores.json

Submission: one row per validation meal (start from validation_template.csv)
  meal_id, source, ingredients, carb_g, protein_g, hei_fg
  ingredients = a dict of free-text ingredient names and estimated grams, as JSON:
                {"white rice": 180, "grilled chicken": 120, "broccoli": 80}
Fill any of the four value columns. A column that is entirely blank is "not submitted";
a column that is filled must be filled for every meal (use {} for an empty plate).

Task 1 (ingredients):
  a_group_f1       The evaluator maps every predicted ingredient name to a course food
                   group (group_mapper.py; names it cannot map are left out and counted
                   in a_unmapped). Per meal F1 between true and predicted sets of food
                   groups; mean over meals.
  a_ingredient_f1  Per meal F1 between true and predicted ingredients, no grouping:
                   names are matched one-to-one with matching.py. TP = matched,
                   FN (missed) = true only, FP (hallucinated) = predicted only,
                   F1 = 2TP / (2TP + FN + FP); mean over meals.
  a_missed, a_hallucinated, a_unmapped   totals over all meals
  a_weight_wmape   100 * sum|M - M_hat| / sum M, M = total meal weight (sum of grams)
  a_weight_mae_g, a_weight_bias_g, a_matched_wmape (grams error on matched ingredients)
Task 2: b_<target>_mae and b_<target>_bias (mean of prediction - truth). hei_fg is
  not scored for meals under 100 kcal (no true value).
Parts that are not submitted get F1 = 0 and errors / counts = 999, so they sort last.
"""
import ast
import csv
import glob
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from matching import normalise, pairs_from_keys  # noqa: E402
from group_mapper import GroupMapper, UNMAPPED  # noqa: E402

TARGETS = ["carb_g", "protein_g", "hei_fg"]
NOT_SUBMITTED_ERR, NOT_SUBMITTED_F1 = 999.0, 0.0
UNSCORED_COMPONENTS = {"deprecated"}


class SubmissionError(Exception):
    pass


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    return [{(k or "").strip().lower(): (v or "").strip() for k, v in r.items()} for r in rows]


def find_submission(res_dir):
    hits = [p for p in glob.glob(os.path.join(res_dir, "**", "*.csv"), recursive=True)
            if "__MACOSX" not in p and not os.path.basename(p).startswith("._")]
    if len(hits) != 1:
        raise SubmissionError("the zip must contain exactly one CSV file, found %d: %s"
                              % (len(hits), [os.path.basename(p) for p in hits]))
    return hits[0]


def number(v, what):
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise SubmissionError("%s is not a number: %r" % (what, v))
    if not math.isfinite(x) or x < 0:
        raise SubmissionError("%s must be a finite, non-negative number: %r" % (what, v))
    return x


def parse_ingredients(cell, meal):
    try:
        d = json.loads(cell)
    except ValueError:
        try:
            d = ast.literal_eval(cell)          # also accept a Python dict with single quotes
        except (ValueError, SyntaxError):
            raise SubmissionError('ingredients for %s is not a dict like {"rice": 150, "chicken": 100}: %r'
                                  % (meal, cell[:80]))
    if not isinstance(d, dict):
        raise SubmissionError("ingredients for %s must be a dict of name -> grams" % meal)
    out = []
    for k, v in d.items():
        if not isinstance(k, str) or not k.strip():
            raise SubmissionError("ingredients for %s has an empty name" % meal)
        out.append((k.strip(), number(v, "grams of %r in %s" % (k, meal))))
    return out


def f1(true, pred):
    if not true and not pred:
        return 1.0
    return 2.0 * len(true & pred) / (len(true) + len(pred))


# ----------------------------------------------------------------- Task 1
def score_task1(sub, ref):
    mapper = GroupMapper(os.path.join(ref, "ground_truth_names.csv"))
    truth, true_group, aliases = {}, {}, {}
    for r in read_csv(os.path.join(ref, "solution_components.csv")):
        m = r["meal_id"]
        truth.setdefault(m, [])
        if r["component"] in UNSCORED_COMPONENTS:
            truth[m].append(("", float(r["grams"])))   # counts toward weight only
            continue
        truth[m].append((r["component"], float(r["grams"])))
        true_group.setdefault(m, set()).add(r["food_group"])
        if r.get("original_name"):
            aliases.setdefault(m, {}).setdefault(r["component"], []).append(r["original_name"])

    gf1, if1 = [], []
    missed = halluc = unmapped = 0
    abs_err = bias = tot = m_err = m_tot = 0.0
    for m in sorted(truth):
        pred = sub[m]
        t_g, p_g = {}, {}
        for n, g in truth[m]:
            if n:
                t_g[normalise(n)] = t_g.get(normalise(n), 0.0) + g
        for n, g in pred:
            p_g[normalise(n)] = p_g.get(normalise(n), 0.0) + g
        t_g.pop("", None)
        p_g.pop("", None)
        pairs = pairs_from_keys(list(t_g), list(p_g), aliases.get(m))
        tp = len(pairs)
        if1.append(1.0 if not t_g and not p_g else 2.0 * tp / (len(t_g) + len(p_g)))
        missed += len(t_g) - tp
        halluc += len(p_g) - tp
        groups = [mapper(n) for n, _ in pred]
        unmapped += sum(g == UNMAPPED for g in groups)
        gf1.append(f1(true_group.get(m, set()), {g for g in groups if g != UNMAPPED}))
        mass, hat = sum(g for _, g in truth[m]), sum(g for _, g in pred)
        abs_err += abs(mass - hat)
        bias += hat - mass
        tot += mass
        for tn, pn in pairs:
            m_err += abs(t_g[tn] - p_g[pn])
            m_tot += t_g[tn]
    n = len(truth)
    return {"a_group_f1": sum(gf1) / n, "a_ingredient_f1": sum(if1) / n,
            "a_missed": float(missed), "a_hallucinated": float(halluc), "a_unmapped": float(unmapped),
            "a_weight_wmape": 100.0 * abs_err / tot, "a_weight_mae_g": abs_err / n,
            "a_weight_bias_g": bias / n,
            "a_matched_wmape": 100.0 * m_err / m_tot if m_tot else NOT_SUBMITTED_ERR}


# ----------------------------------------------------------------- Task 2
def score_task2(rows, sol, t):
    err = bias = 0.0
    n = 0
    for m, s in sol.items():
        if not s[t]:                                     # hei_fg: meal < 100 kcal, no true score
            continue
        y, yhat = float(s[t]), number(rows[m][t], "%s for %s" % (t, m))
        err += abs(yhat - y)
        bias += yhat - y
        n += 1
    return {"b_%s_mae" % t: err / n, "b_%s_bias" % t: bias / n}


def main():
    inp = sys.argv[1] if len(sys.argv) > 1 else "/app/input"
    outp = sys.argv[2] if len(sys.argv) > 2 else "/app/output"
    ref, res = os.path.join(inp, "ref"), os.path.join(inp, "res")
    scores = {"a_group_f1": NOT_SUBMITTED_F1, "a_ingredient_f1": NOT_SUBMITTED_F1}
    for k in ("a_missed", "a_hallucinated", "a_unmapped", "a_weight_wmape", "a_weight_mae_g",
              "a_weight_bias_g", "a_matched_wmape"):
        scores[k] = NOT_SUBMITTED_ERR
    for t in TARGETS:
        scores["b_%s_mae" % t] = scores["b_%s_bias" % t] = NOT_SUBMITTED_ERR
    try:
        sol = {r["meal_id"]: r for r in read_csv(os.path.join(ref, "solution_meals.csv"))}
        rows_list = read_csv(find_submission(res))
        if not rows_list or "meal_id" not in rows_list[0]:
            raise SubmissionError("the CSV needs a meal_id column (start from validation_template.csv)")
        rows = {}
        for i, r in enumerate(rows_list, start=2):
            if r["meal_id"] in rows:
                raise SubmissionError("line %d: duplicate meal_id %s" % (i, r["meal_id"]))
            rows[r["meal_id"]] = r
        extra = sorted(set(rows) - set(sol))
        if extra:
            raise SubmissionError("unknown meal_ids, e.g. %s" % extra[:3])
        attempted = []
        for col in ["ingredients"] + TARGETS:
            if col not in rows_list[0] or all(not r[col] for r in rows_list):
                continue
            blank = sorted(m for m in sol if m not in rows or not rows[m][col])
            if blank:
                raise SubmissionError("%s is filled for some meals but blank or missing for %d, e.g. %s%s"
                                      % (col, len(blank), blank[:3],
                                         " (write {} for a plate with no ingredients)" if col == "ingredients" else ""))
            attempted.append(col)
        if not attempted:
            raise SubmissionError("no column is filled: fill ingredients and/or one of %s" % ", ".join(TARGETS))
        if "ingredients" in attempted:
            sub = {m: parse_ingredients(rows[m]["ingredients"], m) for m in sol}
            scores.update(score_task1(sub, ref))
        for t in TARGETS:
            if t in attempted:
                scores.update(score_task2(rows, sol, t))
    except SubmissionError as e:
        sys.stderr.write("Invalid submission: %s\n" % e)
        sys.exit(1)
    scores = {k: round(v, 4) for k, v in scores.items()}
    os.makedirs(outp, exist_ok=True)
    with open(os.path.join(outp, "scores.json"), "w") as f:
        json.dump(scores, f, indent=2)
    print(json.dumps(scores))


if __name__ == "__main__":
    main()
