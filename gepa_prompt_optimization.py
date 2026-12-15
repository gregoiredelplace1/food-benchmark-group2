"""GEPA-style prompt optimisation, rewritten without DSPy from the dspy.GEPA part of the course notebook 1
(task model Flash-Lite, rewriter Gemini 4 Neon).

The rewriter sees all prompts tried so far with their scores (rejected ones too) and a mini-batch of meals with
the ground truth. A new prompt is kept if it beats its parent on the mini-batch, then scored on 60 validation meals.
--verify compares the best ones on 100 held-out meals (that's how we kept it11 rather than it05).

    python gepa_prompt_optimization.py [--iterations 40] [--verify]
"""
import argparse
import json
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from foodlab.data import Benchmark
from foodlab.kb import FoodDB
from foodlab.scoring import Scorer, parse_ingredients
from foodlab.vlm import load_vlm
from prompts import PROMPTS

ap = argparse.ArgumentParser()
ap.add_argument("--task", default="gemini", help="model doing the task (default: gemini = 3.5 Flash-Lite)")
ap.add_argument("--rewriter", default="gemini-4-neon", help="model rewriting the prompts")
ap.add_argument("--iterations", type=int, default=40)
ap.add_argument("--minibatch", type=int, default=15, help="meals shown to the rewriter at each iteration")
ap.add_argument("--val", type=int, default=60, help="meals used to compare accepted prompts")
ap.add_argument("--check", type=int, default=100, help="local held-out meals for the final check")
ap.add_argument("--train", type=int, default=200, help="meals the mini-batches are drawn from")
ap.add_argument("--memory", type=int, default=12, help="best prompts shown to the rewriter")
ap.add_argument("--rejected", type=int, default=8, help="last rejected prompts shown to the rewriter")
ap.add_argument("--parallel", type=int, default=8, help="Gemini calls in parallel")
ap.add_argument("--start", default="handwritten,portion,handwritten_oil,dspy_gepa,plain",
                help="starting prompts (names in prompts.py)")
ap.add_argument("--verify", action="store_true", help="only run the final check")
args = ap.parse_args()

FORMAT = ('For each food, also estimate its carbohydrate content in grams. '
          'Answer only with JSON: {"food name": {"grams": <number>, "carbs_g": <number>}, ...}')
STATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "experiments", "gepa_state.json")
REFERENCE = ("handwritten", "test2_glucides")        # name of the hand-written prompt (new / in our saved state)


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def instruction_only(prompt):
    """Remove the format sentence of a prompt from prompts.py (FORMAT is appended again)."""
    return re.split(r"\s*(?:For each food, also estimate|Answer (?:only )?with)", prompt)[0].strip()


def full_prompt(instruction):
    return instruction.strip() + " " + FORMAT


def parse_carbs(text):
    vals = re.findall(r'"(?:carbs_g|carbs|carbohydrates?)"\s*:\s*(-?\d+(?:\.\d+)?)', str(text))
    return sum(float(v) for v in vals) if vals else None


# data (training meals only)
bench = Benchmark()
scorer = Scorer(bench)
db = FoodDB()
VAL = bench.sample(bench.fit_ids, round(args.val * 0.78), args.val - round(args.val * 0.78), seed=11)
rest = [m for m in bench.fit_ids if m not in set(VAL)]
TRAIN = bench.sample(rest, round(args.train * 0.78), args.train - round(args.train * 0.78), seed=12)
CHECK = bench.heldout_ids[:args.check]                    # = the 100 meals of compare_vlms.py
assert not set(CHECK) & (set(VAL) | set(TRAIN))

task = load_vlm(args.task, min_seconds_between_calls=0)
rewriter = load_vlm(args.rewriter, min_seconds_between_calls=0)
TASK_MARGIN = "600" if "lite" in task.model_id else "8000"


def answer(instruction, ids):
    """{meal: answer text}, in parallel."""
    os.environ["GEMINI_TOKEN_MARGIN"] = TASK_MARGIN
    p = full_prompt(instruction)

    def one(m):
        try:
            return m, task.ask(bench.image(m), p)
        except Exception as e:
            log("  failed %s: %s" % (m, str(e)[:100]))
            return m, ""
    with ThreadPoolExecutor(args.parallel) as ex:
        return dict(ex.map(one, ids))


def scores(instruction, ids):
    answers = answer(instruction, ids)
    return {m: scorer.meal_score(m, parse_ingredients(answers[m])) for m in ids}, answers


def describe_meal(m, text):
    """What the rewriter sees of one meal: truth, answer, errors."""
    pred = parse_ingredients(text)
    r = scorer.meal(m, pred)
    truth = ", ".join("%s %.0f g" % (n, g) for n, g in sorted(bench.truth(m).items(), key=lambda x: -x[1]))
    ans = ", ".join("%s %.0f g" % (n, g) for n, g in pred.items()) or "(no usable answer)"
    src = "home phone photo" if bench.source(m) == "january" else "cafeteria overhead photo"
    return ("- [%s] score %.2f | TRUE: %s | MODEL: %s | total weight true %.0f g, predicted %.0f g | "
            "missed: %s | not on plate: %s"
            % (src, scorer.meal_score(m, pred), truth, ans, r["true_g"], r["pred_g"],
               ", ".join(r["missed_names"]) or "-", ", ".join(r["hallucinated_names"]) or "-"))


def new_prompt(parent, mb_scores, mb_answers, candidates, rejected):
    """The rewriter sees the whole memory + the failed mini-batch, and proposes a new instruction."""
    tried = sorted(candidates, key=lambda c: -c["val"])
    memory = "\n".join('%d. [validation score %.3f] "%s"' % (i + 1, c["val"], c["instruction"])
                       for i, c in enumerate(tried[:args.memory]))
    if rejected:
        memory += "\n\nRecently REJECTED attempts (did not beat their parent on a mini-batch):\n" + "\n".join(
            '- [mini-batch %.3f vs parent %.3f] "%s"' % (r["mb"], r["mb_parent"], r["instruction"])
            for r in rejected[-args.rejected:])
    worst_first = sorted(mb_scores, key=mb_scores.get)
    examples = "\n".join(describe_meal(m, mb_answers[m]) for m in worst_first)
    # The text below is sent verbatim to the rewriter: keep it unchanged so that cached runs replay.
    text = f"""You are optimising the instruction given to a vision-language model ({task.model_id}).
The model sees ONE meal photo plus the instruction, and must list the foods with their weight in grams.
The photos are either overhead photos of cafeteria plates or phone photos of home meals.
A fixed output-format sentence (JSON with grams and carbohydrates per food) is appended automatically after the instruction: do not write any format instructions yourself.

Each answer is scored per meal as the mean of three numbers in [0, 1]:
- ingredient F1: predicted food names matched to the dietitian's ground-truth names (normalised names, close synonyms accepted; listing an extra food that is not in the ground truth costs as much as missing one),
- food-group F1: same at the level of food groups (vegetables, grains, meat, dairy, ...),
- weight score: 1 - |predicted total grams - true total grams| / true total grams.

MEMORY - every instruction tried so far, best first (score on {len(VAL)} validation meals):
{memory}

PARENT instruction to improve (validation score {parent['val']:.3f}):
"{parent['instruction']}"

Its results on {len(mb_scores)} meals (mean score {np.mean(list(mb_scores.values())):.3f}), worst first:
{examples}

Write ONE new instruction that should score higher ON AVERAGE over many meals.
- Look for systematic error patterns (naming style, extra items, missed items, total weight bias), not for the specific foods above: never mention foods that only appear in these examples.
- Use the memory: keep what made the best instructions work, avoid what failed, and do not repeat an instruction already tried.
- At most 150 words, plain English, no output format.
First write 2-4 sentences of analysis, then the new instruction between <prompt> and </prompt>."""
    os.environ["GEMINI_TOKEN_MARGIN"] = "30000"          # Neon thinks for long: otherwise its answer comes back empty
    out = rewriter.ask(None, text, max_new_tokens=2000)
    if not out.strip():
        log("  empty answer from the rewriter (stop: %s)" % getattr(rewriter, "last_finish_reason", "?"))
    m = re.search(r"<prompt>(.*?)</prompt>", out, re.S)
    return m.group(1).strip().strip('"') if m else None


def save(candidates, rejected):
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    json.dump({"candidates": sorted(candidates, key=lambda c: -c["val"]), "rejected": rejected},
              open(STATE, "w"), indent=1, ensure_ascii=False)


def pick_parent(candidates, rng):
    """Half of the time the best prompt; otherwise a Pareto draw (GEPA): a prompt can be drawn if it is the best
    on at least one validation meal, with a chance proportional to the number of meals it wins."""
    if rng.random() < 0.5:
        return max(candidates, key=lambda c: c["val"])
    wins = [0] * len(candidates)
    for m in VAL:
        best = max(c["per_meal"][m] for c in candidates)
        for i, c in enumerate(candidates):
            wins[i] += c["per_meal"][m] >= best - 1e-9
    return rng.choices(candidates, weights=wins)[0]


# loop
def optimise():
    rng = random.Random(0)
    candidates, rejected = [], []
    log("task %s | rewriter %s | %d iterations, mini-batch %d, validation %d meals"
        % (task.model_id, rewriter.model_id, args.iterations, args.minibatch, len(VAL)))
    for name in args.start.split(","):
        instruction = instruction_only(PROMPTS[name])
        sc, _ = scores(instruction, VAL)
        candidates.append({"name": name, "instruction": instruction, "val": float(np.mean(list(sc.values()))),
                           "per_meal": sc, "iteration": 0})
        log("start %-16s validation %.3f" % (name, candidates[-1]["val"]))
    save(candidates, rejected)

    for it in range(1, args.iterations + 1):
        t0 = time.time()
        parent = pick_parent(candidates, rng)
        batch = rng.sample(TRAIN, args.minibatch)
        mb_parent, answers_parent = scores(parent["instruction"], batch)
        try:
            child = new_prompt(parent, mb_parent, answers_parent, candidates, rejected)
        except Exception as e:                                 # rewriter too slow or unavailable
            log("it %2d: the rewriter failed (%s)" % (it, str(e)[:120]))
            continue
        if not child or any(child == c["instruction"] for c in candidates):
            log("it %2d: no usable new prompt" % it)
            continue
        mb_child, _ = scores(child, batch)
        a, c = np.mean(list(mb_parent.values())), np.mean(list(mb_child.values()))
        if c <= a:
            rejected.append({"instruction": child, "mb": float(c), "mb_parent": float(a), "iteration": it})
            log("it %2d: parent %.3f (%s) -> mini-batch %.3f vs %.3f  rejected  [%.0f s]"
                % (it, parent["val"], parent["name"], c, a, time.time() - t0))
        else:
            sc, _ = scores(child, VAL)
            v = float(np.mean(list(sc.values())))
            candidates.append({"name": "it%02d" % it, "instruction": child, "val": v, "per_meal": sc,
                               "iteration": it, "parent": parent["name"]})
            best = max(x["val"] for x in candidates)
            log("it %2d: parent %.3f (%s) -> mini-batch %.3f vs %.3f  ACCEPTED, validation %.3f%s  [%.0f s]"
                % (it, parent["val"], parent["name"], c, a, v, "  <- BEST" if v >= best else "", time.time() - t0))
        save(candidates, rejected)
    return candidates


def verify(candidates):
    """The 3 best prompts (GEPA validation) against the hand-written prompt, on local meals never seen by the loop."""
    tried = sorted(candidates, key=lambda c: -c["val"])
    to_test = [c for c in tried if c["name"] in REFERENCE] + [c for c in tried if c["name"] not in REFERENCE][:3]
    log("check on %d local held-out meals (never seen by the loop)" % len(CHECK))
    ref = None
    for c in to_test:
        answers = answer(c["instruction"], CHECK)
        preds = {m: parse_ingredients(answers[m]) for m in CHECK}
        s = scorer.score(preds)
        ms = np.array([scorer.meal_score(m, preds[m]) for m in CHECK])
        truth = np.array([bench.meals.at[m, "carb_g"] for m in CHECK])
        direct = np.array([parse_carbs(answers[m]) or 0.0 for m in CHECK])
        usda = np.array([db.nutrients(preds[m])[1]["carb_g"] if preds[m] else 0.0 for m in CHECK])
        diff = "" if ref is None else "  | vs hand-written: %+.3f ± %.3f" % ((ms - ref).mean(),
                                                                            (ms - ref).std(ddof=1) / np.sqrt(len(ms)))
        ref = ms if ref is None else ref
        log("%-15s (val %.3f) meal score %.3f | ingr F1 %.3f | group F1 %.3f | weight %.1f %% | missed %d invented %d"
            " | carbs MAE direct %.1f g, USDA %.1f g, mean %.1f g%s"
            % (c["name"], c["val"], ms.mean(), s["ingredient_f1"], s["group_f1"], s["weight_wmape"], s["missed"],
               s["hallucinated"], np.abs(direct - truth).mean(), np.abs(usda - truth).mean(),
               np.abs((direct + usda) / 2 - truth).mean(), diff))
    print("\nBest prompt on the GEPA validation meals (%.3f):\n\n%s\n" % (tried[0]["val"], full_prompt(tried[0]["instruction"])))
    print("(a difference larger than ~2x the ± uncertainty is a real effect)")


if args.verify:
    state = json.load(open(STATE))
    verify([{"name": c.get("name", c.get("nom")), "instruction": c["instruction"], "val": c["val"]}
            for c in state.get("candidates", state.get("candidats"))])
else:
    verify(optimise())
