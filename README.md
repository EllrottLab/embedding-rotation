


## Install embedding kit

```
pip install embkit
```

## Data Prep

### Download TCGA RNASeq

Go to https://bmeg.io and obtain a credentials file (under the Analyze -> Access menu)

You'll get an example command command line that looks something like 

```bash
echo '{"OauthEmail":"myemail@gmail.com","OauthAccessToken":"some_long_code","OauthExpires":1775794969} ' > bmeg_credentials.json
```

Run the RNA seq data fetching script
```bash
./prep/tcga-rna-fetch-convert.py
```

## Building Model Library

```
nextflow build_models.nf --outdir models
```

## Figures

### Figure 1: Model and experiment outline
Panel 1: VAE model alignment example

### Figures 2: Performance analysis : Pan Cancer Gene imputation 
Panel 1: RMSD & subtype recognition (pan cancer) vs dimensions of VAE
Panel 2: Accuracy vs #of genes used for rotational alignment
Panel 3: Demonstrate per cancer RMSD and molecular subtype recognition (using best dimension from previous panel)
Panel 4: Example based and worst reconstructed values from single samples

### Figure 3: Cross cohort transformation

Panel 1: molecular subtype recogntion vs number of anchor genes
Panel 2: UMAP of TCGA BRCA vs MetaBric UMAP before and after rotation
Panel 3: Sankey Left: TCGA Value, Center: Embedding based prediction, Right: decoded based prediction

### Figure 4: Cross data modailty transformation
Panel 1: RMSD vs Class recognition across classes
Panel 2: RNA -> RPPA Train FNN vs rotation matrix across cancer types and training set sizes
Panel 3: Sankey Methylation -> RNA -> RPPA