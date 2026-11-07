#!/usr/bin/env nextflow

include { trainVAE } from "./wflib/process.nf"

var rna_base = [
    decode_layers: "2048,5120",
    encode_layers: "5120,2048",
    normalization: "expMinMax",
    loss: "mse",
    schedule: "350:0.0"
]
workflow trainRNA {
    take: dims
    take: seeds

    main:
        tcga_grid = Channel.from(dims).combine(seeds).map { dim, seed ->
            rna_base + [latent_dim: dim, seed: seed]
        }
        tcga = tcga_grid.map { item ->
            item + [
                input_file: file("${projectDir}/data/tcga.tumor.hugo.brca.tsv"),// BRCA (TCGA) Only
                name: "tcga.brca.rna_tumor_${item.seed}", // matches genesplit naming: <base>_<seed>
                sampling: false
            ]
        } | trainVAE
}

workflow {
    def dims = [64, 128, 256, 512, 768, 1024, 1280]
    def seeds = [42, 123, 456, 789, 101112]
    trainRNA(dims, seeds)
}
