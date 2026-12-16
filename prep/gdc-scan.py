#!/usr/bin/env python

import argparse
import json
import logging
import os
import sys
import shutil
import time
from tqdm import tqdm

import requests

URL_BASE = "https://api.gdc.cancer.gov/"
TOKEN = None
client = requests


def get_file(file_id, path, retries=5):
    """ download a file from gdc, save in path """
    if os.path.isfile(path):
        return path
    endpoint = 'data/{}'.format(file_id)
    for attempt in range(retries):
        try:
            req = client.get(URL_BASE + endpoint, timeout=60)
            req.raise_for_status()
            break
        except requests.exceptions.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    if not os.path.exists( os.path.dirname(path) ):
        os.makedirs(os.path.dirname(path))
    with open(path, 'wb') as out:
        out.write(req.content)
    return path


def download_row(row, outdir, retries=5):
    """ Downloads one query_gdc row into outdir/<file_id>.tsv. Already-downloaded files are
    skipped (reruns resume for free). A file that still fails after retries is logged and
    skipped rather than raised, so one bad file (or a GDC outage) can't crash the whole scrape. """
    outPath = '{}/{}.tsv'.format(outdir, row['file_id'])
    if os.path.exists(outPath):
        return True
    try:
        get_file(row['file_id'], outPath + ".tmp", retries=retries)
        shutil.move(outPath + ".tmp", outPath)
        return True
    except requests.exceptions.RequestException as e:
        logging.warning(f"giving up on {row['file_id']} after {retries} attempts: {e}")
        return False


def query_gdc(endpoint, params):
    """
    query_gdc makes a query to the GDC API while handling common issues
    like pagination, retries, etc.

    The return value is an iterator.
    """
    # Copy input params to avoid modification.
    params = dict(params)
    page_size = 100
    params['size'] = page_size

    # With a GET request, the filters parameter needs to be converted
    # from a dictionary to JSON-formatted string
    if 'filters' in params:
        params['filters'] = json.dumps(params['filters'])

    headers = None
    if TOKEN is not None:
        headers = {
            "X-Auth-Token" : TOKEN
        }
    failCount = 0
    # Iterate through all the pages.
    with tqdm(total=page_size) as pbar:
        while True:
            try:
                req = client.get(URL_BASE + endpoint, params=params, headers=headers)
                data = req.json()
                
                if 'data' not in data:
                    print("Bad return %s" % (data))
                    failCount += 1
                    if failCount >= 10:
                        raise Exception("Too many failures")
                    time.sleep(10)
                else:
                    failCount = 0
                    data = data['data']
                    hits = data.get("hits", [])
                    if len(hits) == 0:
                        return
                    for hit in hits:
                        yield hit
                    pbar.total = data['pagination']['total']
                    pbar.update( data['pagination']['count'] )
                    # Get the next page.
                    params['from'] = data['pagination']['from'] + page_size
            except Exception as e:
                if failCount >= 10:
                    logging.warning(str(e))
                    logging.warning(json.dumps(params))
                    raise
                failCount += 1
                print("Connection Issue %s" % (e))
                time.sleep(10)

# The GDC API requires you to request that nested fields be expanded.
# https://docs.gdc.cancer.gov/API/Users_Guide/Appendix_A_Available_Fields/#cases-field-groups
#
# Note that (as of this writing) we are expanding most but
# not all possible fields. Mostly we're skipping "files" data.
expand_case_fields = ",".join("""
demographic
diagnoses
diagnoses.treatments
exposures
family_histories
project
project.program
samples
samples.annotations
samples.portions
samples.portions.analytes
samples.portions.analytes.aliquots
samples.portions.analytes.aliquots.annotations
samples.portions.analytes.aliquots.center
samples.portions.analytes.annotations
samples.portions.annotations
samples.portions.center
samples.portions.slides
samples.portions.slides.annotations
summary
summary.data_categories
summary.experimental_strategies
tissue_source_site
type
""".strip().split())

# These are the fields we want to keep from the GDC Case (BMEG Case).
keep_case_fields = """
diagnoses
demographic
disease_type
primary_site
summary
project
""".strip().split()

expand_project_fields = ",".join("""
dbgap_accession_number
disease_type
name
primary_site
project_id
released
state
program
summary
""".strip().split())


def scrapeProjects(outfile):
    projectOut = open(outfile, "w")
    for row in query_gdc("projects", {"expand": expand_project_fields}):
        projectOut.write(json.dumps(row))
        projectOut.write("\n")
    projectOut.close()


def scrapeCases(outfile):
    # Crawl all cases, samples, aliquots to generate
    # BMEG Cases, Samples, and Aliquots.
    parameters={}
    parameters['expand'] = expand_case_fields
    case_gids = []
    caseOut = open(outfile, "w")

    for row in query_gdc("cases", parameters):
        caseOut.write(json.dumps(row))
        caseOut.write("\n")

    caseOut.close()

def scrapeCompounds(outdir):
    """ the only way to get drugs is to download files and parse them"""
    my_filters = json.loads("""
    {"op":"and","content":[{"op":"in","content":{"field":"files.data_type","value":["Clinical data"]}},{"op":"in","content":{"field":"files.tags","value":["drug"]}}]}
    """)

    parameters = {'filters' : my_filters}
    for row in query_gdc("legacy/files", parameters):
        get_file(row['file_id'], '{}/{}.tsv'.format(outdir, row['file_id']))

def scrapeFiles(outfile):
    # Restricted to TCGA + exactly the 3 file categories the RNA/RPPA/methylation preps need --
    # unfiltered, this endpoint covers every file in all of GDC (1.3M+), not just TCGA.
    parameters = { "filters" : {
        "op" : "and",
        "content":[{
            "op" : "in",
            "content": {
                "field" : "cases.project.program.name",
                "value":["TCGA"]
            }
        },{
            "op" : "in",
            "content": {
                "field" : "access",
                "value":["open"]
            }
        },{
            "op" : "or",
            "content":[{
                "op" : "and",
                "content":[{
                    "op" : "in",
                    "content": {"field": "experimental_strategy", "value": ["RNA-Seq"]}
                },{
                    "op" : "in",
                    "content": {"field": "analysis.workflow_type", "value": ["STAR - Counts"]}
                }]
            },{
                "op" : "in",
                "content": {"field": "experimental_strategy", "value": ["Reverse Phase Protein Array"]}
            },{
                "op" : "and",
                "content":[{
                    "op" : "in",
                    "content": {"field": "data_type", "value": ["Methylation Beta Value"]}
                },{
                    "op" : "in",
                    "content": {"field": "platform", "value": ["Illumina Human Methylation 450"]}
                }]
            }]
        }]
    } }
    # cases.samples (not just the deeper .portions.analytes.aliquots chain) is needed so
    # sample_type -- a sibling scalar field on the same samples object -- comes back too;
    # rna_prep.py needs it to split tumor vs normal. (Do NOT use the 'fields' param for this:
    # unlike 'expand', it's exclusive and replaces the whole default field set.)
    parameters['expand'] = ",".join(["cases", "cases.aliquot_ids", "cases.project", "cases.samples", "cases.samples.portions.analytes.aliquots", "index_files"])

    filesOut = open(outfile, "w")

    for row in query_gdc("files", parameters):
        filesOut.write(json.dumps(row))
        filesOut.write("\n")
    filesOut.close()

def scrapeExpression(outdir):
    parameters = { "filters" : {
        "op" : "and",
        "content":[{
            "op" : "in",
            "content": {
                "field" : "cases.project.program.name",
                "value":["TCGA"]
            }
        },{
            "op" : "in",
            "content": {
                "field" : "data_category",
                "value":["Transcriptome Profiling"]
            }
        },{
            "op" : "in",
            "content": {
                "field" : "access",
                "value":["open"]
            }
        },{
            "op" : "in",
            "content" : {
                "field" : "experimental_strategy",
                "value":["RNA-Seq"]
            }
        },{
            "op" : "in",
            "content" : {
                "field" : "analysis.workflow_type",
                "value":["STAR - Counts"]
            }
        }]
    } }
    failed = [row['file_id'] for row in query_gdc("files", parameters) if not download_row(row, outdir)]
    if failed:
        print(f"{len(failed)} expression files failed after retries -- rerun this job to retry them")

def scrapeRPPA(outdir):
    parameters = { "filters" : {
        "op" : "and",
        "content":[{
            "op" : "in",
            "content": {
                "field" : "cases.project.program.name",
                "value":["TCGA"]
            }
        },{
            "op" : "in",
            "content": {
                "field" : "data_category",
                "value":["Proteome Profiling"]
            }
        },{
            "op" : "in",
            "content": {
                "field" : "access",
                "value":["open"]
            }
        },{
            "op" : "in",
            "content" : {
                "field" : "experimental_strategy",
                "value":["Reverse Phase Protein Array"]
            }
        }]
    } }
    failed = [row['file_id'] for row in query_gdc("files", parameters) if not download_row(row, outdir)]
    if failed:
        print(f"{len(failed)} RPPA files failed after retries -- rerun this job to retry them")

def scrapeMethylation(outdir):
    parameters = { "filters" : {
        "op" : "and",
        "content":[{
            "op" : "in",
            "content": {
                "field" : "cases.project.program.name",
                "value":["TCGA"]
            }
        },{
            "op" : "in",
            "content": {
                "field" : "data_type",
                "value":["Methylation Beta Value"]
            }
        },{
            "op" : "in",
            "content": {
                "field" : "access",
                "value":["open"]
            }
        },{
            "op" : "in",
            "content" : {
                "field" : "platform",
                "value":["Illumina Human Methylation 450"]
            }
        }]
    } }
    failed = [row['file_id'] for row in query_gdc("files", parameters) if not download_row(row, outdir)]
    if failed:
        print(f"{len(failed)} methylation files failed after retries -- rerun this job to retry them")

def scrapeOpenMaf(outdir):
    parameters = { "filters" : {
        "op" : "and",
        "content":[{
            "op" : "in",
            "content": {
                "field" : "data_category",
                "value":["Simple Nucleotide Variation"]
            }
        },{
            "op" : "in",
            "content": {
                "field" : "access",
                "value":["open"]
            }
        }]
    } }
    for row in query_gdc("files", parameters):
        outPath = '{}/{}.maf.gz'.format(outdir, row['file_id'])
        if not os.path.exists(outPath):
            get_file(row['file_id'], outPath + ".tmp" )
            shutil.move(outPath + ".tmp", outPath)
        #print(row)

def scrapeControlledMaf(outdir):
    parameters = { "filters" : {
        "op" : "and",
        "content":[{
            "op" : "in",
            "content": {
                "field" : "data_category",
                "value":["Simple Nucleotide Variation"]
            }
        },{
            "op" : "in",
            "content": {
                "field" : "access",
                "value":["controlled"]
            }
        }]
    } }
    for row in query_gdc("files", parameters):
        outPath = '{}/{}.maf.gz'.format(outdir, row['file_id'])
        if not os.path.exists(outPath):
            get_file(row['file_id'], outPath + ".tmp" )
            shutil.move(outPath + ".tmp", outPath)
        #print(row)




if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("-e", "--endpoint", default=URL_BASE)
    parser.add_argument("-t", "--token", default=None)
    parser.add_argument("method")
    parser.add_argument("dest")

    args = parser.parse_args()

    URL_BASE = args.endpoint
    if args.token is not None:
        with open(args.token, "rt") as handle:
            TOKEN = handle.read().strip()

    if args.method == "projects":
        scrapeProjects(args.dest)
    if args.method == "cases":
        scrapeCases(args.dest)
    if args.method == "files":
        scrapeFiles(args.dest)
    if args.method == "compounds":
        scrapeCompounds(args.dest)
    if args.method == "expression":
        scrapeExpression(args.dest)
    if args.method == "rppa":
        scrapeRPPA(args.dest)
    if args.method == "methylation":
        scrapeMethylation(args.dest)
    if args.method == "open-maf":
        scrapeOpenMaf(args.dest)
    if args.method == "controlled-maf":
        scrapeControlledMaf(args.dest)
