"""Score predictions for TRAINING meals locally, with the leaderboard's metrics.

  python3 score_local.py --data DATA_DIR --predictions my_local_predictions.csv

The file has the submission format (meal_id, ingredients, carb_g, protein_g, hei_fg)
with one row for every meal in --ids (default: local_val_ids.txt next to this script).
It runs the same scoring program as the platform (leaderboard_score.py).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PROGRAM = ["leaderboard_score.py", "matching.py", "group_mapper.py", "taxonomy.py"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="unzipped benchmark folder")
    ap.add_argument("--predictions", required=True, help="submission-format CSV for the held-out meals")
    ap.add_argument("--ids", default=os.path.join(HERE, "local_val_ids.txt"))
    a = ap.parse_args()

    ids = set(open(a.ids).read().split())
    meals = pd.read_csv(os.path.join(a.data, "training_meals.csv"))
    comps = pd.read_csv(os.path.join(a.data, "training_components.csv"))
    tmp = tempfile.mkdtemp()
    ref, res = os.path.join(tmp, "in/ref"), os.path.join(tmp, "in/res")
    os.makedirs(ref)
    os.makedirs(res)
    meals[meals.meal_id.isin(ids)][["meal_id", "source", "total_mass_g", "carb_g", "protein_g", "hei_fg"]] \
        .to_csv(os.path.join(ref, "solution_meals.csv"), index=False)
    comps[comps.meal_id.isin(ids)].to_csv(os.path.join(ref, "solution_components.csv"), index=False)
    shutil.copy(os.path.join(a.data, "ground_truth_names.csv"), ref)
    shutil.copy(a.predictions, os.path.join(res, "predictions.csv"))
    for f in PROGRAM:
        shutil.copy(os.path.join(HERE, f), tmp)
    r = subprocess.run([sys.executable, os.path.join(tmp, "leaderboard_score.py"),
                        os.path.join(tmp, "in"), os.path.join(tmp, "out")], capture_output=True, text=True)
    shutil.rmtree(tmp)
    if r.returncode:
        sys.exit(r.stderr.strip())
    for k, v in json.loads(r.stdout).items():
        if v != 999.0:
            print(f"{k:24s} {v}")


if __name__ == "__main__":
    main()
