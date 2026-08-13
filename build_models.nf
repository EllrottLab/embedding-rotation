#!/usr/bin/env nextflow

include { trainVAE } from "./wflib/process.nf"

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
                input_file: file("./data/tcga.tumor.hugo.brca.tsv"),// BRCA (TCGA) Only
                name: "tcga.brca.rna_tumor",
                sampling: false
            ]
        }

        metabric_grid = Channel.from(dims.collect { dim -> metabric_base + [latent_dim: dim] })
        metabric = metabric_grid.map { item ->
            item + [
                input_file: file("./data/metabric.hugo.tsv"),
                name: "metabric.rna_tumor",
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
                    input_file: file("./data/rppa.tsv"),
                    name: "tcga.rppa_tumor",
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
                    input_file: file("./data/tcga_HM450.hdf5"),
                    group: "hm450",
                    name: "tcga.hm450_tumor",
                    sampling: false
                ]
            } | trainVAE
}

workflow {
    def dims = [64, 128, 256, 512, 768, 1024, 1280]
    trainRNA(dims)
    trainRPPA(dims)
    trainHM450(dims)
}
