

process trainVAE {
    maxForks 1 // Only one instance of this process runs at a time
    storeDir "${params.outdir}"
    beforeScript 'export LD_LIBRARY_PATH=/gpfs/home/kcoulter/miniforge3/envs/format_tcga/lib:$LD_LIBRARY_PATH' // NEW TO FIX NUMPY... No Functional Differences

    input:
    // ----- Input --------------------------------------------------------
    val params_map

    // ----- Output -------------------------------------------------------
    output:
    path "${params_map.name}.${params_map.latent_dim}.model"
    path "*_kc_exploratory_stats.tsv", optional: true
    path "*_feature_stats.tsv", optional: true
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
        --save-stats \
        -o ${params_map.name}.${params_map.latent_dim}.model

    """
}

