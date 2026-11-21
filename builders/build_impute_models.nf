#!/usr/bin/env nextflow

splitScript = file("${projectDir}/../prep/gene-split.py")

include { trainVAE } from "./wflib/process.nf"

process geneSplit {
    storeDir "${params.outdir}"

    input:
    val param_map
    output:
    tuple val(param_map.seed), val(param_map.overlap), path("${param_map.output_prefix}.set1.tsv"), emit: set1
    tuple val(param_map.seed), val(param_map.overlap), path("${param_map.output_prefix}.set2.tsv"), emit: set2
    path "${param_map.output_prefix}.shared.tsv", emit: shared

    script:
    """
    ${splitScript} --seed ${param_map.seed} --overlap ${param_map.overlap} ${param_map.input_file} ${param_map.output_prefix}
    """
}

workflow {
    def seeds = [42, 123, 456, 789, 101112] + (1..20).toList()
    def dim = 512
    def overlaps = [10, 25, 50, 75, 90]

    Channel.from(seeds)
        .combine(Channel.from(overlaps))
        .map { seed, overlap ->
            [
                seed: seed,
                overlap: overlap,
                input_file: file("${projectDir}/../data/tcga.tumor.hugo.tsv"),
                output_prefix: "gene_split_${seed}_overlap${overlap}"
            ]
        } | geneSplit

    geneSplit.out.set1.concat(geneSplit.out.set2)
        .map { seed, overlap, splitFile ->
            [
                name: "TCGA-${splitFile.baseName.endsWith('set1') ? 'SETA' : 'SETB'}-RNA-AE-${dim}-${seed}-O${overlap}",
                seed: seed, // split seed is also the training seed
                input_file: splitFile,
                latent_dim: dim,
                decode_layers: "2048,5120",
                encode_layers: "5120,2048",
                normalization: "expMinMax",
                loss: "mse",
                schedule: "300:0.00",
                sampling: false
            ]
        } | trainVAE
}
