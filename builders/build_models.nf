#!/usr/bin/env nextflow

include { trainVAE } from "./wflib/process.nf"

params.dims = "64,128,256,512,768,1024,1280" // Comma-separated latent dims (Ex: --dims 512)
params.modalities = "rna,rppa,hm450" // Comma-separated subset of rna, rppa, hm450 (Ex: --modalities hm450)

var rna_base = [
    decode_layers: "2048,5120",
    encode_layers: "5120,2048",
    normalization: "expMinMax",
    loss: "mse",
    schedule: "350:0.0"
]

var metabric_base = [
    decode_layers: "2048,5120",
    encode_layers: "5120,2048",
    normalization: "minMax", // Already Log2
    loss: "mse",
    schedule: "350:0.0"
]

var rppa_base = [
    decode_layers: "512,512",
    encode_layers: "512,512",
    normalization: "minMax",
    loss: "mse",
    schedule: "350:0.0"
]

var hm450_base = [
    decode_layers: "2400",
    encode_layers: "2400",
    loss: "mse", // No Normalization
    schedule: "350:0.0",
    zero_mask: 0.05
]

workflow trainRNA {
    take: dims

    main:
        tcga_grid = Channel.from(dims.collect { dim -> rna_base + [latent_dim: dim] })
        tcga = tcga_grid.map { item ->
            item + [
                input_file: file("${projectDir}/../data/tcga.tumor.hugo.brca.tsv"),// BRCA (TCGA) Only
                name: "TCGA-BRCA-RNA-AE-${item.latent_dim}",
                sampling: false
            ]
        }

        metabric_grid = Channel.from(dims.collect { dim -> metabric_base + [latent_dim: dim] })
        metabric = metabric_grid.map { item ->
            item + [
                input_file: file("${projectDir}/../data/metabric.hugo.tsv"),
                name: "META-RNA-AE-${item.latent_dim}",
                sampling: false
            ]
        }

        tcga.concat(metabric) | trainVAE
}

workflow trainRPPA {
    take: dims

    main:
        Channel.from(dims.collect { dim -> rppa_base + [latent_dim: dim] })
            .map { item ->
                item + [
                    input_file: file("${projectDir}/../data/rppa.tsv"),
                    name: "TCGA-RPPA-AE-${item.latent_dim}",
                    sampling: false
                ]
            } | trainVAE
}

workflow trainHM450 {
    take: dims

    main:
        Channel.from(dims.collect { dim -> hm450_base + [latent_dim: dim] })
            .map { item ->
                item + [
                    input_file: file("${projectDir}/../data/tcga_HM450.hdf5"),
                    group: "hm450",
                    name: "TCGA-METH-AE-${item.latent_dim}",
                    sampling: false
                ]
            } | trainVAE
}

workflow {
    def dims = params.dims.toString().tokenize(",").collect { it.trim() as int }
    def modalities = params.modalities.toString().tokenize(",").collect { it.trim() }
    if ("rna" in modalities) trainRNA(dims)
    if ("rppa" in modalities) trainRPPA(dims)
    if ("hm450" in modalities) trainHM450(dims)
}
