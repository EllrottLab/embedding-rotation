#!/usr/bin/env python
# Prints every ordered source/target modality pair, one per line, for run_experiments.sh to filter by source
import itertools
import os
import sys

sys.path.append(os.path.abspath(".."))
import cross_modality_matrix_common as cc

for source, target in itertools.permutations(sorted(cc.MODALITY_SPECS), 2):
    print(source, target)
