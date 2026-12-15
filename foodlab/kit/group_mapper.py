"""Map a free-text ingredient name to a course food group (standard library only).

Order of attempts:
  1. Lookup: the normalised name equals a known name (a training-set component
     name or its original source name, from ground_truth_names.csv).
  2. Taxonomy rules: the course taxonomy's keyword rules (taxonomy.py), e.g. any
     name containing "chicken" -> poultry, tried on the raw and the normalised name.
  3. Matching: the name matches known names under the ingredient-matching rules
     (matching.same_food); the most frequent group among those matches is used.
  4. Otherwise "unmapped". Unmapped names are left out of the predicted food-group
     set (no credit, no penalty) and counted on the leaderboard.
"""
import collections
import csv

from matching import normalise, same_food
import taxonomy as tx

UNMAPPED = "unmapped"


class GroupMapper:
    def __init__(self, names_csv):
        self.exact = {}
        votes = collections.defaultdict(collections.Counter)
        with open(names_csv, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                n = int(r.get("n_training_meals") or 1)
                for name in (r["component"], r.get("original_names", "")):
                    for part in name.split("|"):
                        if part.strip():
                            votes[normalise(part)][r["food_group"]] += n
        for k, c in votes.items():
            self.exact[k] = c.most_common(1)[0][0]
        self.by_head = collections.defaultdict(list)       # speeds up rule 2
        for k in self.exact:
            self.by_head[k.split()[-1]].append(k)
        self.cache = {}

    def __call__(self, name):
        if name in self.cache:
            return self.cache[name]
        n = normalise(name)
        g = self.exact.get(n)
        if g is None:
            g = tx.food_group(tx.normalise(name.lower()), strict=True) or (n and tx.food_group(n, strict=True))
        if not g and n:
            cands = set(self.by_head.get(n.split()[-1], [])) | {k for k in self.exact if k[0] == n[0]}
            hits = collections.Counter(self.exact[k] for k in cands if same_food(n, k))
            if hits:
                g = hits.most_common(1)[0][0]
        g = g or UNMAPPED
        self.cache[name] = g
        return g
