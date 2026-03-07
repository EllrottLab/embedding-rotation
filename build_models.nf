#!/usr/bin/env nextflow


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



var rna_grid = [
    [
        latent_dim: 64,
        decode_layers: "2048,5120",
        encode_layers: "5120,2048",
        normalization: "expMinMax",
        loss: "mse",
        schedule: "20:0,20:0.1,40:.3,40:.4,80:.5"
    ],[
        latent_dim: 128,
        decode_layers: "2048,5120",
        encode_layers: "5120,2048",
        normalization: "expMinMax",
        loss: "mse",
        schedule: "20:0,20:0.1,40:.3,40:.4,80:.5"
    ],[
        latent_dim: 256,
        decode_layers: "2048,5120",
        encode_layers: "5120,2048",
        normalization: "expMinMax",
        loss: "mse",
        schedule: "20:0,20:0.1,40:.3,40:.4,80:.5"
    ],[
        latent_dim: 512,
        decode_layers: "2048,5120",
        encode_layers: "5120,2048",
        normalization: "expMinMax",
        loss: "mse",
        schedule: "20:0,20:0.1,40:.3,40:.4,80:.5"
    ],[
        latent_dim: 768,
        decode_layers: "2048,5120",
        encode_layers: "5120,2048",
        normalization: "expMinMax",
        loss: "mse",
        schedule: "20:0,20:0.1,40:.3,40:.4,80:.5"
    ]
]

var rppa_grid = [
    [
        latent_dim: 32,
        decode_layers: "512,512",
        encode_layers: "512,512",
        normalization: "minMax",
        loss: "mse",
        schedule: "20:0,20:0.1,40:.3,40:.4,80:.5"
    ], [
        latent_dim: 64,
        decode_layers: "512,512",
        encode_layers: "512,512",
        normalization: "minMax",
        loss: "mse",
        schedule: "20:0,20:0.1,40:.3,40:.4,80:.5"
    ], [
        latent_dim: 128,
        decode_layers: "512,512",
        encode_layers: "512,512",
        normalization: "minMax",
        loss: "mse",
        schedule: "20:0,20:0.1,40:.3,40:.4,80:.5"
    ], [
        latent_dim: 256,
        decode_layers: "512,512",
        encode_layers: "512,512",
        normalization: "minMax",
        loss: "mse",
        schedule: "20:0,20:0.1,40:.3,40:.4,80:.5"
    ], [
        latent_dim: 512,
        decode_layers: "512,512",
        encode_layers: "512,512",
        normalization: "minMax",
        loss: "mse",
        schedule: "20:0,20:0.1,40:.3,40:.4,80:.5"
    ], [
        latent_dim: 768,
        decode_layers: "512,512",
        encode_layers: "512,512",
        normalization: "minMax",
        loss: "mse",
        schedule: "20:0,20:0.1,40:.3,40:.4,80:.5"
    ],
]

var hm450_grid = [
    [
        latent_dim: 512,
        decode_layers: "2400",
        encode_layers: "2400",
        loss: "mse",
        schedule: "20:0.1,20:0.3",
        zero_mask: 0.05
    ],[
        latent_dim: 768,
        decode_layers: "2400",
        encode_layers: "2400",
        loss: "mse",
        schedule: "20:0.1,20:0.3",
        zero_mask: 0.05
    ]
]

workflow { 
    rna_grid_channel = Channel.from(rna_grid)
    tcga_training = rna_grid_channel.map( {
        item -> 
            return item + [ 
                input_file: file("./data/tcga.tumor.hugo.tsv"),
                name: "tcga.rna_tumor"
            ]
    })

    metabric_training = rna_grid_channel.map( {
        item -> 
            return item + [ 
                input_file: file("./data/metabric.hugo.tsv"),
                name: "metabric.rna_tumor"
            ]
    })

    rppa_training_channel = Channel.from(rppa_grid)
    rppa_training = rppa_training_channel.map( {
        item -> {
            return item + [
                input_file: file("./data/rppa.tsv"), 
                name: "tcga.rppa_tumor"
            ]
        }
    })

    hm450_training_channel = Channel.from(hm450_grid)
    hm450_training = hm450_training_channel.map( {
        item -> {
            return item + [
                input_file: file("./data/tcga_HM450.hdf5"),
                group: "hm450",
                name: "tcga.hm450_tumor"
            ]
        }
    })

    tcga_training.concat( metabric_training, rppa_training, hm450_training ) | trainVAE
}
    
