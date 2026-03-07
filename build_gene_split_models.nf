

splitScript = file("./scripts/gene-split.py")

process trainVAE {
    maxForks 1 // Only one instance of this process runs at a time
    storeDir "${params.outdir}"

    input:
    // ----- Input --------------------------------------------------------
    val params_map

    // ----- Output -------------------------------------------------------
    output:
    path "${params_map.name}.${params_map.latent_dim}.model"
    // ----- Script -------------------------------------------------------
    script:
    def norm_arg = (params_map.normalization) ? "-n ${params_map.normalization}" : ""
    def zero_arg = (params_map.zero_mask) ? "--zero-mask ${params_map.zero_mask}" : ""
    def group_arg = (params_map.group) ? "-g ${params_map.group}" : ""

    """
    embkit model train-vae \
        -l ${params_map.latent_dim} \
        --decode-layers ${params_map.decode_layers} \
        --encode-layers ${params_map.encode_layers} \
        $norm_arg \
        $zero_arg \
        --loss ${params_map.loss} \
        --schedule ${params_map.schedule} \
        ${params_map.input_file} \
        $group_arg \
        -o ${params_map.name}.${params_map.latent_dim}.model
    """
}


process geneSplit {
    storeDir "${params.outdir}"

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

    Channel.from(seeds)
        .map { seed -> 
            [
                seed: seed,
                input_file: file("./data/tcga.tumor.hugo.tsv"),
                output_prefix: "gene_split_${seed}"
            ]
        } | geneSplit
        
        geneSplit.out.set1.view()
        geneSplit.out.set2.view()

    geneSplit.out.set1.concat(geneSplit.out.set2)
        .map { file -> 
            [
                name: file.baseName,
                input_file: file,
                latent_dim: 256,
                decode_layers: "2048,5120",
                encode_layers: "5120,2048",
                normalization: "expMinMax",
                loss: "mse",
                schedule: "20:0,20:0.1,40:.3,40:.4,80:.5"
            ]
        } | trainVAE

}