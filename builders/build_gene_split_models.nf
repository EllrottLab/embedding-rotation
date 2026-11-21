
splitScript = file("${projectDir}/../prep/gene-split.py")

include { trainVAE } from "./wflib/process.nf"

process geneSplit {
    storeDir "${params.outdir}"

    input:
    val param_map
    output:
    tuple val(param_map.seed), path("${param_map.output_prefix}.set1.tsv"), emit: set1
    tuple val(param_map.seed), path("${param_map.output_prefix}.set2.tsv"), emit: set2

    script:

    """
    ${splitScript} --seed ${param_map.seed} ${param_map.input_file} ${param_map.output_prefix}
    """
}

workflow { 
    def seeds = [42, 123, 456, 789, 101112]
    def dims = [64, 128, 256, 512, 768, 1024, 1280] // full

    Channel.from(seeds)
        .map { seed -> 
            [
                seed: seed,
                input_file: file("${projectDir}/../data/tcga.tumor.hugo.tsv"),
                output_prefix: "gene_split_${seed}"
            ]
        } | geneSplit
        
        geneSplit.out.set1.view()
        geneSplit.out.set2.view()

    geneSplit.out.set1.concat(geneSplit.out.set2).combine(dims)
        .map { seed, file, dim ->
            [
                name: "TCGA-${file.baseName.endsWith('set1') ? 'SETA' : 'SETB'}-RNA-AE-${dim}-${seed}",
                seed: seed, // split seed is also the training seed
                input_file: file,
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
