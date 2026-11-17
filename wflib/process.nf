params.max_forks = 1 // Trainings run at once per pipeline (Ex: --max_forks 3); size by GPU memory per model

process trainVAE {
    maxForks params.max_forks
    storeDir "${params.outdir}"
    
    input:
    // ----- Input --------------------------------------------------------
    val params_map

    // ----- Output -------------------------------------------------------
    output:
    path "${params_map.name}.${params_map.latent_dim}.model"
    path "*.losses_stats.tsv", optional: true
    path "*.latent_mu.tsv", optional: true
    path "*.latent_std.tsv", optional: true
    path "*.stats.tsv", optional: true
    // ----- Script -------------------------------------------------------
    script:
    def norm_arg = (params_map.normalization) ? "-n ${params_map.normalization}" : ""
    def zero_arg = (params_map.zero_mask) ? "--zero-mask ${params_map.zero_mask}" : ""
    def group_arg = (params_map.group) ? "-g ${params_map.group}" : ""
    def seed_arg = (params_map.seed != null) ? "--seed ${params_map.seed}" : ""
    def sampling_arg = (params_map.sampling != false) ? "--sampling" : "--no-sampling" // Default to sampling. This should not be necessary,


    """
    embkit model train-vae \
        -l ${params_map.latent_dim} \
        --decode-layers ${params_map.decode_layers} \
        --encode-layers ${params_map.encode_layers} \
        $norm_arg \
        $zero_arg \
        --loss ${params_map.loss} \
        --schedule ${params_map.schedule} \
        $sampling_arg \
        ${params_map.input_file} \
        $group_arg \
        $seed_arg \
        --save-stats \
        --save-latent \
        -o ${params_map.name}.${params_map.latent_dim}.model

    """
}

