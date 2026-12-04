# Manual Fetch and Setup

The steps below gather, process, and load all of the data used in the experiments outlined below. Run all commands from the repo root unless otherwise specified. All TCGA modalities (RNA, RPPA, HM450) are primary tumor samples only, one sample per patient. Though data appears to be provided via GitLFS, this is not yet available. 

> **Note:** The BMEG and GDC servers occasionally drop long-running connections. [`gdc-scan.py`](gdc-scan.py) retries a dropped request up to 10 times before exiting. Ensure that downloads have completed successfully and that dataset sizes are as expected before continuing [`(test_fetch.py)`](test_fetch.py). 

## [GDC](https://gdc.cancer.gov/developers/gdc-application-programming-interface-api)

TCGA RPPA, HM450 methylation (beta values), and file metadata are pulled from the [GDC API](https://gdc.cancer.gov/developers/gdc-application-programming-interface-api). Each fetch is filtered to TCGA primary tumor files, and the file metadata maps GDC file IDs to TCGA sample barcodes for both the RPPA and methylation builds. Raw downloads are kept in `data/raw/` (git-ignored).

### HM450 Probe Manifest
The GDC reference file [`HM450.hg38.manifest.gencode.v36.tsv.gz`](https://api.gdc.cancer.gov/v0/data/021a2330-951d-474f-af24-1acd77e7664f): 
(md5 `e163fc110043abb5a7ef623816383bb9`)
```bash
mkdir -p data/raw
curl -sSf -o data/raw/HM450.hg38.manifest.gencode.v36.tsv.gz \
    https://api.gdc.cancer.gov/v0/data/021a2330-951d-474f-af24-1acd77e7664f
md5sum data/raw/HM450.hg38.manifest.gencode.v36.tsv.gz   
# expect e163fc110043abb5a7ef623816383bb9
```

### RPPA and Methylation Fetch
```bash
./prep/gdc-scan.py files data/raw/files.json
./prep/gdc-scan.py rppa data/raw/rppa
./prep/gdc-scan.py methylation data/raw/hm450
```

### RPPA and Methylation Prep
```bash
./prep/rppa_prep.py -r data/raw/rppa -f data/raw/files.json -o data/rppa.tsv
./prep/load_methylation.py data/raw/HM450.hg38.manifest.gencode.v36.tsv.gz data/raw/files.json data/raw/hm450 data/tcga_HM450.hdf5
```

### Cancer-Type Labels
`gdan_labels.tsv` is downloaded manually from the [CCG-TMP-2022 publication page](https://gdc.cancer.gov/about-data/publications/CCG-TMP-2022) using the [GDC Data Transfer Tool](https://gdc.cancer.gov/access-data/gdc-data-transfer-tool). The file has 2 tab-separated columns and no header: 
- A 12-character TCGA patient barcode 
- A `<TISSUE>_<subtype>` label (e.g. `TCGA-RZ-AB0B	UVM_1`). 

BRCA subtypes map as:
-  `BRCA_1` = LumA, 
- `BRCA_2` = LumB, 
- `BRCA_3` = Basal, 
- `BRCA_4` = Her2 
- `BRCA_5`/Normal: **`EXCLUDED`**

**Expected output** (`data/`): `rppa.tsv`, `tcga_HM450.hdf5`, `gdan_labels.tsv`

## [BMEG](https://bmeg.io)
Prior to pulling data from BMEG, ensure that the GDC setup steps are completed first. Files downloaded from GDC aid in subsetting TCGA to its BRCA subset. 

TCGA RNA-seq is pulled from [BMEG](https://bmeg.io), which requires a credentials file available for request from the [BMEG Access Menu](https://bmeg.io/analyze/access). You'll receive a command resembling the following:
```bash
echo '{"OauthEmail":"myemail@gmail.com","OauthAccessToken":"some_long_code","OauthExpires":another_code} ' > bmeg_credentials.json
```

TCGA RNA-seq can be fetched & converted with:
```bash
./prep/tcga-rna-fetch-convert.py
```

The script also writes the TCGA BRCA RNA-seq subset (`tcga.tumor.hugo.brca.tsv`) using the BRCA labels in `gdan_labels.tsv`. Ensure `gdan_labels.tsv` is downloaded first (see [GDC](#gdc)).

**Expected output** (`data/`): `tcga.tumor.hugo.tsv`, `tcga.tumor.ensembl.tsv`, `tcga.normal.hugo.tsv`, `hgnc_complete_set.txt`, `tcga.tumor.hugo.brca.tsv`

## Sample Intersection
Once TCGA RNA, RPPA, and HM450 are built (see [GDC](#gdc) and [BMEG](#bmeg)), [`build_tcga_isect_index.py`](../scripts/build_tcga_isect_index.py) caches the TCGA RNA ∩ RPPA ∩ HM450 sample IDs used by [`generate_embeddings.py`](../scripts/generate_embeddings.py) `-i`. Like all `scripts/` files, it runs from `scripts/`:
```bash
cd scripts && ./build_tcga_isect_index.py
```

**Expected output** (`data/`): `tcga_isect_ids.txt`


## cBioPortal
METABRIC is pulled from its [cBioPortal study](https://www.cbioportal.org/study/summary?id=brca_metabric). The script downloads the full study, which provides the clinical PAM50 subtypes and the Illumina microarray expression matrix. [`metabric_fix_rna.py`](metabric_fix_rna.py) then converts the expression matrix to samples × probes and drops the 16 samples with missing values (1980 → 1964):

```bash
bash prep/metabric_download.sh
tar -xzf data/brca_metabric.tar.gz -C data/
./prep/metabric_fix_rna.py data/brca_metabric/data_mrna_illumina_microarray.txt data/metabric.hugo.tsv
```

**Expected output** (`data/`): `brca_metabric.tar.gz`, `brca_metabric/`, `metabric.hugo.tsv`

## Verify Data Setup
Once the [GDC](#gdc), [BMEG](#bmeg), and [cBioPortal](#cbioportal) steps are complete, [`test_fetch.py`](test_fetch.py) checks that TCGA RNA, RPPA, HM450, and METABRIC have the expected samples, features, labels, and cross-dataset overlaps. 
```bash
./prep/test_fetch.py
```
