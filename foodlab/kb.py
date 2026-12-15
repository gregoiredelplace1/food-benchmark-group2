"""Knowledge base: the USDA Food and Nutrient Database for Dietary Studies (FNDDS 2019-2020).

Two tables (public domain, exported to data/):
  usda_fndds_foods.csv     5,229 foods as eaten, with energy, carbohydrate, protein and fibre per 100 g
  usda_fndds_portions.csv  21,439 household portions with their weight in grams ("1 cup, cooked" = 158 g)

    db = FoodDB()
    db.search("white rice")              # candidate entries, best first
    db.portions(56205008)                # reference portions of one entry
    db.nutrients({"white rice": 180})    # grams x per-100 g values, per item and in total
"""
import os
import re
import sys

import numpy as np
import pandas as pd

from .data import KIT, ROOT

sys.path.insert(0, KIT)
from matching import normalise   # noqa: E402  (the leaderboard's own name normaliser)

NUTRIENTS = ["energy_kcal", "carb_g", "protein_g", "fiber_g"]
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
_SKIP_PORTIONS = ("quantity not specified", "fl oz", "guideline amount")


def _clean(s):
    """Lower-case and drop database filler so short food names compare fairly."""
    s = re.sub(r"\b(nfs|ns as to [a-z ]+|not further specified)\b", " ", s.lower())
    return re.sub(r"[^a-z0-9% ]+", " ", s).strip()


class FoodDB:
    def __init__(self, data_dir=None):
        d = data_dir or os.path.join(ROOT, "data")
        self.foods = pd.read_csv(os.path.join(d, "usda_fndds_foods.csv"))
        self._portions = pd.read_csv(os.path.join(d, "usda_fndds_portions.csv"))
        self._norm = [normalise(_clean(x)) for x in self.foods.description]
        self._head = [set(normalise(_clean(x.split(",")[0])).split()) for x in self.foods.description]
        self._generic = self.foods.description.str.contains(r"NFS|NS as to|, raw$|, plain", regex=True).values.astype(float)
        self._len = np.array([len(c.split()) for c in self._norm])
        self._memo = {}
        self._emb = self._encoder = None
        self._emb_path = os.path.join(d, "usda_fndds_embeddings.npy")

    # ---------------------------------------------------------------- retrieval
    def search(self, name, k=5, method="fuzzy", vlm=None):
        """Candidate database entries for a free-text food name, best first.

        method="fuzzy":  string similarity (rapidfuzz, no model needed)
        method="embed":  meaning similarity (a small sentence-embedding model)
        method="rerank": fuzzy + embedding candidates, then a language model picks (pass vlm=...)
        """
        if method == "rerank":
            cand = pd.concat([self.search(name, 6, "fuzzy"), self.search(name, 6, "embed")]) \
                .drop_duplicates("food_code").reset_index(drop=True)
            listing = "\n".join("%d. %s" % (i + 1, d) for i, d in enumerate(cand.description))
            answer = vlm.chat([{"role": "user", "content": RERANK_PROMPT.format(name=name, listing=listing)}],
                              max_new_tokens=8)
            m = re.search(r"\d+", answer)
            pick = int(m.group()) - 1 if m and 0 < int(m.group()) <= len(cand) else 0
            order = [pick] + [i for i in range(len(cand)) if i != pick]
            return cand.iloc[order[:k]].reset_index(drop=True)
        scores = self._embed_scores(name) if method == "embed" else self._fuzzy_scores(name)
        top = np.argsort(-scores, kind="stable")[:k]
        out = self.foods.iloc[top][["food_code", "description"] + NUTRIENTS].copy()
        out.insert(2, "score", np.round(scores[top], 3))
        return out.reset_index(drop=True)

    def match(self, name, method="fuzzy", vlm=None):
        """The single best entry (a row) for a food name. Results are remembered."""
        key = (name, method)
        if key not in self._memo:
            self._memo[key] = self.search(name, 1, method, vlm).iloc[0]
        return self._memo[key]

    def _fuzzy_scores(self, name):
        from rapidfuzz import fuzz
        q = normalise(name)
        head = q.split()[-1] if q else ""
        s = np.array([fuzz.token_set_ratio(q, c) for c in self._norm]) / 100.0
        s += 0.10 * np.array([head in h for h in self._head])          # the food itself, not a dish containing it
        s += 0.04 * self._generic                                      # prefer "NFS" / plain entries
        s -= 0.015 * np.abs(self._len - len(q.split()))                # prefer entries without extra words
        return s

    def _embed_scores(self, name):
        from sentence_transformers import SentenceTransformer
        if self._encoder is None:
            self._encoder = SentenceTransformer(EMBED_MODEL)
        if self._emb is None:
            if os.path.exists(self._emb_path):
                self._emb = np.load(self._emb_path).astype(np.float32)
            else:
                self._emb = self._encoder.encode(list(self.foods.description), normalize_embeddings=True,
                                                 show_progress_bar=False)
                np.save(self._emb_path, self._emb.astype(np.float16))
        q = self._encoder.encode([name], normalize_embeddings=True)[0]
        return self._emb @ q

    # ---------------------------------------------------------------- portions
    def portions(self, food_code, k=4):
        """Reference household portions of one entry: [(description, grams), ...]."""
        p = self._portions[self._portions.food_code == food_code]
        p = p[~p.portion.str.lower().str.contains("|".join(_SKIP_PORTIONS))]
        return list(zip(p.portion.head(k), p.grams.head(k)))

    def portion_notes(self, ingredients, method="fuzzy", vlm=None):
        """Text block for a prompt: each named food with its matched entry and reference portions."""
        lines = []
        for name in ingredients:
            m = self.match(name, method, vlm)
            ps = "; ".join("%s = %g g" % (d, g) for d, g in self.portions(m.food_code))
            if ps:
                lines.append('- %s -> USDA "%s": %s' % (name, m.description, ps))
        return "\n".join(lines)

    # ---------------------------------------------------------------- nutrients
    def nutrients(self, ingredients, method="fuzzy", vlm=None):
        """grams x per-100 g values. Returns (per-item table, totals dict)."""
        rows = []
        for name, grams in ingredients.items():
            m = self.match(name, method, vlm)
            rows.append({"ingredient": name, "grams": grams, "usda_entry": m.description, "match_score": m.score,
                         **{n: round(grams * m[n] / 100.0, 1) for n in NUTRIENTS}})
        table = pd.DataFrame(rows, columns=["ingredient", "grams", "usda_entry", "match_score"] + NUTRIENTS)
        return table, {n: round(float(table[n].sum()), 1) for n in NUTRIENTS}


RERANK_PROMPT = """A food on a plate was described as: "{name}"
Which database entry is the best match? Prefer the plain, cooked, ready-to-eat form.
{listing}
Answer with the number only."""

REVISE_PROMPT = """You estimated the foods in this photo as:
{first}

Reference portion weights from the USDA food database:
{notes}

Look at the photo again. For each food, judge how many reference portions are on the plate and
correct the grams where your first estimate does not fit. Keep the food names.
Answer only with JSON: {{"food name": grams, ...}}"""


def revise_with_portions(vlm, image, first, db, method="fuzzy"):
    """Second pass: show the VLM its first answer next to USDA reference portions and let it revise."""
    import json
    from .scoring import parse_ingredients
    if not first:
        return first
    notes = db.portion_notes(first, method, vlm)
    if not notes:
        return first
    answer = vlm.ask(image, REVISE_PROMPT.format(first=json.dumps(first), notes=notes))
    revised = parse_ingredients(answer)
    return revised or first


def cap_to_portions(first, db, method="fuzzy", vlm=None):
    """Plausibility check without a model call: no single food may weigh more than its
    largest USDA reference portion. Returns (corrected answer, list of changes)."""
    out, changes = {}, []
    for name, grams in first.items():
        ps = db.portions(db.match(name, method, vlm).food_code, k=50)
        limit = max((g for _, g in ps), default=None)
        if limit and grams > limit:
            changes.append("%s: %g g -> %g g" % (name, grams, limit))
            grams = limit
        out[name] = grams
    return out, changes
