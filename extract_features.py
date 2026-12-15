"""Frozen Qwen3-VL-2B features with the course's extract_vlm (as in its scripts/extract_features.py), same layers.

    python extract_features.py train | val | test

For val / test it first checks on 20 training photos that we get the course's features back.
"""
import sys

import numpy as np

import common as C
from foodlab.features import available, extract_vlm, load_features, save_features
from foodlab.vlm import load_vlm

SPLIT = sys.argv[1] if len(sys.argv) > 1 else "val"
b = C.bench
vlm = load_vlm("qwen")

if SPLIT == "train":
    ids = list(b.meals.index)
    paths = [b.image(m) for m in ids]
    name = "qwen"
else:
    if "qwen" in available():                           # same features as the course's?
        course_ids, F = load_features("qwen")
        mine = extract_vlm(vlm, [b.image(m) for m in course_ids[:20]], progress=False)
        for c in C.LAYERS:
            a, p = mine[c], F[c][:20]
            cos = (a * p).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(p, axis=1))
            print("check %-12s cosine similarity with the course's features: min %.4f, mean %.4f"
                  % (c, cos.min(), cos.mean()), flush=True)
            assert cos.min() > 0.98, "features differ from the course's: do not mix them"
    val_ids, val_img, test_ids, test_img = C.validation_and_test()
    ids, paths, name = (val_ids, val_img, "qwen-val") if SPLIT == "val" else (test_ids, test_img, "qwen-test")

save_features(name, ids, extract_vlm(vlm, paths))
print("saved %d feature vectors in cache/features/%s.npz" % (len(ids), name))
