#!/usr/bin/env python
# Prints the ordered source/target pairs covered by the BulkFormer, omics and GigaPath matrices (BulkFormer family,
# RNA/Meth/RPPA/BF-93M, and the GigaPath/GigaPath-attn motif), for the FFNN jobs in run_experiments.sh.
import itertools

BULKFORMER = ["bf37m", "bf50m", "bf93m", "bf127m", "bf147m"]
OMICS = ["rna", "meth", "rppa", "bf93m"]
WSI = ["gigapath", "gigapath_attn"]
GIGAPATH_MOTIF = ["rna", "meth", "rppa", "bf93m", "gigapath", "gigapath_attn"]

pairs = set(itertools.permutations(BULKFORMER, 2))
pairs |= set(itertools.permutations(OMICS, 2))
pairs |= {(s, t) for s, t in itertools.permutations(GIGAPATH_MOTIF, 2) if s in WSI or t in WSI}

for source, target in sorted(pairs):
    print(source, target)
