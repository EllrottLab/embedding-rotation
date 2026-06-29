#!/usr/bin/env nextflow

splitScript = file("./scripts/gene-split.py")

include { trainVAE } from "./wflib/process.nf"

process geneSplit {
    storeDir "${params.genesplit_dir}"

    input:
    val param_map
    output:
    path "${param_map.output_prefix}.set1.tsv", emit: set1
    path "${param_map.output_prefix}.set2.tsv", emit: set2

    script:
    """
    ${splitScript} --seed ${param_map.seed} ${param_map.input_file} ${param_map.output_prefix}
    """
}

workflow {
    def seeds = [42, 123, 456, 789, 101112]
    def dims  = [512] //[64, 128, 256, 512, 768, 1024, 1280] # Choosing based on RMSD, BA
    def betas = ["0", "1e-6", "1e-5", "1e-4", "1e-3", "1e-2", "1e-1", "1"]

    Channel.from(seeds)
        .map { seed ->
            [
                seed: seed,
                input_file: file("./data/tcga.tumor.hugo.tsv"),
                output_prefix: "gene_split_${seed}"
            ]
        } | geneSplit

    geneSplit.out.set1.concat(geneSplit.out.set2)
        .combine(Channel.from(dims))
        .combine(Channel.from(betas))
        .map { splitFile, dim, beta ->
            [
                name: "${splitFile.baseName}.${beta}",
                input_file: splitFile,
                latent_dim: dim,
                decode_layers: "2048,5120",
                encode_layers: "5120,2048",
                normalization: "expMinMax",
                loss: "mse",
                schedule: "300:${beta}",
                sampling: true
            ]
        } | trainVAE
}
