"""Method 4: routing by photo source.

Cafeteria photos: foods from an MLP head on frozen Qwen features. Home photos (all test photos count as home):
foods from Flash-Lite with the GEPA prompt. Weight from a ridge head, carbs = mean of (ridge + MLP) / 2 and Flash-Lite.

    python method_4_routing.py local     # train on 2,340 meals, score on the 583 held-out ones
    python method_4_routing.py submit    # train on all 2,923 meals, write the Codabench zip
"""
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import common as C
from foodlab.features import load_features
from foodlab.scoring import Scorer, parse_ingredients
from foodlab.vlm import load_vlm
from prompts import PROMPTS

MODE = sys.argv[1] if len(sys.argv) > 1 else "local"
SEEDS, HIDDEN, EPOCHS = 5, 512, 80
THRESHOLDS = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45]
HOME_PROMPT = "gepa_it11"         # Flash-Lite foods on home photos
CARB_PROMPT = "handwritten"       # Flash-Lite carbs averaged with the heads' carbs
torch.set_num_threads(max(1, os.cpu_count() - 2))

b = C.bench
scorer = Scorer(b)
if MODE == "local":
    train = list(b.fit_ids)
    meals = list(b.heldout_ids)
    sources = {m: b.source(m) for m in meals}
    images = {m: b.image(m) for m in meals}
elif MODE == "submit":
    train = list(b.meals.index)
    val_ids, val_img, test_ids, test_img = C.validation_and_test()
    val_tpl = pd.read_csv(os.path.join(b.dir, "validation_template.csv"))
    meals = val_ids + test_ids
    sources = {**dict(zip(val_tpl.meal_id, val_tpl.source)), **{m: "january" for m in test_ids}}
    images = dict(zip(meals, val_img + test_img))
else:
    sys.exit("mode: local | submit")


def inputs(name, ids, src):
    """Qwen features + photo-source flag (1 = home photo)."""
    ids_f, F = load_features(name)
    pos = {m: i for i, m in enumerate(ids_f)}
    X = np.hstack([F[c][[pos[m] for m in ids]] for c in C.LAYERS])
    return np.hstack([X, np.array([[src[m] == "january"] for m in ids], float)]).astype(np.float32)


Xtr = inputs("qwen", train, {m: b.source(m) for m in train})
if MODE == "local":
    Xte = inputs("qwen", meals, sources)
else:
    Xte = np.vstack([inputs("qwen-val", val_ids, sources), inputs("qwen-test", test_ids, sources)])
mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd

# targets: the official food names (ground_truth_names.csv) seen at least once in training
official = set(pd.read_csv(os.path.join(b.dir, "ground_truth_names.csv")).component)
VOC = sorted({n for m in train for n in b.truth(m)} & official)
iv = {n: i for i, n in enumerate(VOC)}
Y = np.zeros((len(train), len(VOC)), np.float32)            # 1 if the food is in the meal
LG = np.zeros((len(train), len(VOC)), np.float32)           # log(1 + grams) of the food
for r, m in enumerate(train):
    for n, g in b.truth(m).items():
        if n in iv:
            Y[r, iv[n]], LG[r, iv[n]] = 1.0, np.log1p(g)
LT = np.log1p(b.meals.loc[train, "total_mass_g"].values.astype(np.float32))
LC = np.log1p(b.meals.loc[train, "carb_g"].values.astype(np.float32))
print("training on %d meals | %d official foods | %d meals to predict" % (len(train), len(VOC), len(meals)), flush=True)


class Net(nn.Module):                     # same network as foodlab.heads.MLPHead (course), + a carbs output
    def __init__(self, d, v, h):
        super().__init__()
        self.trunk = nn.Sequential(nn.Dropout(0.1), nn.Linear(d, h), nn.GELU(), nn.Dropout(0.3))
        self.presence, self.grams = nn.Linear(h, v), nn.Linear(h, v)
        self.total, self.carbs = nn.Linear(h, 1), nn.Linear(h, 1)

    def forward(self, x):
        z = self.trunk(x)
        return self.presence(z), self.grams(z), self.total(z)[:, 0], self.carbs(z)[:, 0]


HUBER = nn.HuberLoss(reduction="none")


def loss_fn(out, y, lg, lt, lc):
    p, g, t, c = out
    bce = nn.functional.binary_cross_entropy_with_logits(p, y)
    h_grams = (HUBER(g, lg) * y).sum() / y.sum().clamp(min=1)     # grams: only for the foods present
    return bce * 10 + h_grams + HUBER(t, lt).mean() + HUBER(c, lc).mean()


def train_net(X, targets, seed):
    """One network, workshop recipe (MLPHead): AdamW + OneCycle, batch 64."""
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    net = Net(X.shape[1], len(VOC), HIDDEN)
    steps = (len(X) + 63) // 64
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=EPOCHS * steps)
    T = [torch.tensor(a) for a in (X, *targets)]
    for _ in range(EPOCHS):
        net.train()
        perm = rng.permutation(len(X))
        for k in range(steps):
            i = perm[k * 64:(k + 1) * 64]
            opt.zero_grad()
            loss_fn(net(T[0][i]), *[t[i] for t in T[1:]]).backward()
            opt.step()
            sched.step()
    return net


def predict(nets, X):
    """Mean over the seeds -> presence probabilities, log grams, carbs."""
    with torch.no_grad():
        outs = [[o.numpy() for o in n.eval()(torch.tensor(X))] for n in nets]
    prob = np.mean([1 / (1 + np.exp(-o[0])) for o in outs], 0)
    return prob, np.mean([o[1] for o in outs], 0), np.expm1(np.mean([o[3] for o in outs], 0))


def decode(prob, lg, total, threshold, max_items=12):
    """Like foodlab.heads.to_ingredients: foods above the threshold, grams rescaled to the total weight."""
    threshold = np.broadcast_to(np.asarray(threshold, float), (len(prob),))
    res = []
    for r in range(len(prob)):
        idx = [i for i in np.argsort(-prob[r])[:max_items] if prob[r, i] >= threshold[r]] or [int(np.argmax(prob[r]))]
        w = np.maximum(np.expm1(lg[r, idx]), 3.0)
        w = w / w.sum() * max(total[r], 1.0)
        res.append({VOC[i]: round(float(g), 1) for i, g in zip(idx, w)})
    return res


def ridge_log(Xa, ya, Xb, alpha=1000.0):
    """Closed-form ridge on log(1 + target), as in foodlab.heads.RidgeHead (intercept not penalised)."""
    Za = np.hstack([Xa, np.ones((len(Xa), 1), np.float32)])
    Zb = np.hstack([Xb, np.ones((len(Xb), 1), np.float32)])
    A = Za.T @ Za + alpha * np.eye(Za.shape[1])
    A[-1, -1] -= alpha
    return np.expm1(Zb @ np.linalg.solve(A, Za.T @ ya))


# 1) 20 % of the training meals held out: one presence threshold per photo source
held = np.random.RandomState(42).rand(len(train)) < 0.2
held_ids = list(np.array(train)[held])
targets = (Y, LG, LT, LC)
nets = []
for s in range(SEEDS):
    nets.append(train_net(Xtr[~held], [t[~held] for t in targets], s))
    print("  network %d/%d trained (80 %% part)" % (s + 1, SEEDS), flush=True)
prob, lg, _ = predict(nets, Xtr[held])
total_held = ridge_log(Xtr[~held], LT[~held], Xtr[held])
THRESHOLD = {}
for src in ["n5k", "january"]:
    sel = [r for r, m in enumerate(held_ids) if b.source(m) == src]
    f1 = {t: scorer.score(dict(zip([held_ids[r] for r in sel], decode(prob[sel], lg[sel], total_held[sel], t))))
          ["ingredient_f1"] for t in THRESHOLDS}
    THRESHOLD[src] = max(f1, key=f1.get)
    print("threshold %-8s %.2f (F1 on the held-out 20 %% = %.3f)" % (src, THRESHOLD[src], f1[THRESHOLD[src]]), flush=True)

# 2) retrain on all training meals, then predict
nets = [train_net(Xtr, targets, 100 + s) for s in range(SEEDS)]
prob, lg, carbs_mlp = predict(nets, Xte)
total = ridge_log(Xtr, LT, Xte)                                    # total weight: linear head
carbs = np.maximum((ridge_log(Xtr, LC, Xte) + carbs_mlp) / 2, 0.0)   # carbs: mean of ridge and MLP
carbs_heads = np.round(carbs, 1)                                    # before Flash-Lite (heads only)
mlp_foods = decode(prob, lg, total, np.array([THRESHOLD[sources[m]] for m in meals]))

# 3) Flash-Lite: carbs on every photo, foods on home photos
flash_lite = load_vlm(C.FLASH_LITE, min_seconds_between_calls=0)


def ask(m, prompt):
    try:
        return flash_lite.ask(images[m], PROMPTS[prompt])
    except Exception as e:                                         # not cached and no key, or API error
        print("  Flash-Lite failed on %s: %s" % (m, str(e)[:120]), flush=True)
        return None


with ThreadPoolExecutor(8) as ex:
    carb_answers = list(ex.map(lambda m: ask(m, CARB_PROMPT), meals))
n = 0
for r, answer in enumerate(carb_answers):
    values = re.findall(r'"carbs_g"\s*:\s*(\d+(?:\.\d+)?)', answer or "")
    if values:
        carbs[r] = (carbs[r] + sum(float(x) for x in values)) / 2
        n += 1
print("Flash-Lite carbs used for %d of %d meals" % (n, len(meals)), flush=True)

home = [r for r, m in enumerate(meals) if sources[m] == "january"]
with ThreadPoolExecutor(8) as ex:
    home_answers = list(ex.map(lambda r: ask(meals[r], HOME_PROMPT), home))
final = list(mlp_foods)
n = 0
for r, answer in zip(home, home_answers):
    gem = parse_ingredients(answer) if answer else None
    if gem:                                                        # no answer: keep the MLP foods
        k = max(total[r], 1.0) / max(sum(gem.values()), 1.0)
        final[r] = {f: round(g * k, 1) for f, g in gem.items()}
        n += 1
print("home photos with Flash-Lite foods: %d of %d" % (n, len(home)), flush=True)
carbs = np.round(carbs, 1)

# 4) outputs
if MODE == "local":
    true_carbs = b.meals.loc[meals, "carb_g"].values.astype(float)

    def row(label, preds, rs):
        s = scorer.score({meals[r]: preds[r] for r in rs})
        e = carbs[list(rs)] - true_carbs[list(rs)]
        print("  %-22s ingr F1 %.3f | group F1 %.3f | weight %.1f %% | missed %4d invented %4d | carbs MAE %.2f g"
              % (label, s["ingredient_f1"], s["group_f1"], s["weight_wmape"], s["missed"], s["hallucinated"],
                 np.abs(e).mean()))

    for src, label in [("n5k", "CAFETERIA"), ("january", "HOME"), (None, "ALL")]:
        rs = [r for r, m in enumerate(meals) if src is None or sources[m] == src]
        print("%s (%d meals)" % (label, len(rs)))
        row("MLP head only", mlp_foods, rs)
        row("method 4 (routing)", final, rs)
    os.makedirs(C.EXPERIMENTS, exist_ok=True)
    for name, preds, c in [("method4_routing", final, carbs), ("mlp_head", mlp_foods, carbs_heads)]:
        pd.DataFrame({"meal_id": meals, "source": [sources[m] for m in meals],
                      "ingredients": [json.dumps(d) for d in preds], "carb_g": c, "protein_g": "", "hei_fg": ""}) \
            .to_csv(os.path.join(C.EXPERIMENTS, "local_predictions_%s.csv" % name), index=False)
    open(os.path.join(C.EXPERIMENTS, "local_ids_583.txt"), "w").write("\n".join(meals))
    print("saved in outputs/experiments/")
else:
    nt = len(test_ids)
    print("%d test photos | mean weight %.0f g | mean carbs %.1f g"
          % (nt, np.mean([sum(f.values()) for f in final[-nt:]]), carbs[-nt:].mean()))
    C.write_submission("method4_routing", meals, final, carbs)
