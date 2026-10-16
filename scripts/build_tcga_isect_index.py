#!/usr/bin/env python

"""One-time build of the TCGA RNA/Meth/RPPA sample intersection ID list.

Run this whenever the underlying TCGA data files change; generate_embeddings.py's
-i/--intersect path reads the cached output instead of reloading all three
full modalities on every run.
"""

import sys
import os
sys.path.append(os.path.abspath(".."))
sys.path.append(os.path.abspath("../.."))
import common

OUTPATH = "../data/tcga_isect_ids.txt"

def __main__():
    _, _, _, isect, _, _, _ = common.load_tcga_all()
    with open(OUTPATH, "w") as f:
        f.write("\n".join(isect))
    print(f"Saved {len(isect)} intersection sample IDs to {OUTPATH}")

if __name__ == "__main__":
    __main__()
