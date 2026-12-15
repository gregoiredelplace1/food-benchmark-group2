"""Data access for the workshop: the course Food Image Benchmark (training set only).

The 974 validation meals are never used here. Everything is developed on the training
set; the meals in ``local_val_ids.txt`` (a fixed, stratified 20 %) are our held-out set.
"""
import json
import os
import random

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                      # the repository root
KIT = os.path.join(HERE, "kit")

_CANDIDATES = [
    os.environ.get("FOOD_DATA", ""),
    os.path.join(ROOT, "food_benchmark"),
    os.path.join(ROOT, "..", "nutrition_benchmark", "build", "public"),
    "/content/food_benchmark",
]


def find_data_dir():
    """Return the folder that holds training_meals.csv (set FOOD_DATA to override)."""
    for c in _CANDIDATES:
        if c and os.path.exists(os.path.join(c, "training_meals.csv")):
            return os.path.abspath(c)
    raise FileNotFoundError(
        "Benchmark data not found. Unzip food_benchmark.zip next to the notebooks "
        "(so that food_benchmark/training_meals.csv exists) or set the FOOD_DATA variable.")


class Benchmark:
    """Training meals, their components and the fixed splits used in the workshop."""

    def __init__(self, data_dir=None):
        self.dir = data_dir or find_data_dir()
        self.meals = pd.read_csv(os.path.join(self.dir, "training_meals.csv")).set_index("meal_id", drop=False)
        self.components = pd.read_csv(os.path.join(self.dir, "training_components.csv"))
        self.names = pd.read_csv(os.path.join(self.dir, "ground_truth_names.csv"))
        self.groups = pd.read_csv(os.path.join(self.dir, "food_groups.csv"))
        self.heldout_ids = sorted(set(open(os.path.join(KIT, "local_val_ids.txt")).read().split())
                                  & set(self.meals.index))
        self.fit_ids = sorted(set(self.meals.index) - set(self.heldout_ids))

    def image(self, meal_id):
        return os.path.join(self.dir, "training", "images", meal_id + ".jpg")

    def truth(self, meal_id):
        """The true ingredients of one meal as {name: grams}."""
        return json.loads(self.meals.at[meal_id, "ingredients"])

    def source(self, meal_id):
        return self.meals.at[meal_id, "source"]

    def sample(self, pool, n_n5k, n_january, seed=0):
        """A small, reproducible sample with a fixed number of meals per source."""
        rng = random.Random(seed)
        out = []
        for src, n in (("n5k", n_n5k), ("january", n_january)):
            ids = [m for m in pool if self.meals.at[m, "source"] == src]
            out += rng.sample(ids, n)
        return sorted(out)

    def workshop_splits(self):
        """Small fixed subsets for the VLM sections (model calls are slow or rate-limited).

        tune   : 30 meals the optimiser learns from
        select : 30 meals used to choose between candidate prompts
        test   : 40 held-out meals, looked at once per method
        """
        path = os.path.join(ROOT, "data", "workshop_splits.json")
        if os.path.exists(path):
            return json.load(open(path))
        dev = self.sample(self.fit_ids, 40, 20, seed=1)
        rng = random.Random(2)
        rng.shuffle(dev)
        splits = {"tune": sorted(dev[:30]), "select": sorted(dev[30:]),
                  "test": self.sample(self.heldout_ids, 26, 14, seed=3)}
        json.dump(splits, open(path, "w"), indent=1)
        return splits
