import re 

PGX_TO_TASK_NAMES = {
    "Variant/Haplotypes": "dbSNP_ID",
    "Gene": "GENE_SYMBOL",
    "Drug(s)": "DRUG_NAME",
    "Phenotype Category": "PHENOTYPE_CATEGORY",
    "Significance": "SIGNIFICANCE",
    "Is/Is Not associated": "ASSOCIATED",
    "Direction of effect": "DIRECTION",
    "Notes": "NOTES",
    "Sentence": "SENTENCE",
    "Alleles": "ALLELE_PharmGKB",
}

RSID_PATTERN = re.compile(r"^rs\d+$")

CHIP_FILE= "23andme_v5_hg19_ref.txt.gz"
PHARMGKB_FILE = "var_drug_ann.tsv"
CLINVAR_FILE = "clinicalVariants.tsv"
GENOTYPES_FILE = "customer_genotypes.txt"

CHIP_COLNAMES = []
PGX_COLNAMES = []
CLINVAR_COLNAMES = ["Variant","Gene","Type","Evidence","Drug","Phenotype"]
GENOTYPE_COLNAMES = ["rsid","chromosome","position","genotype"]
ALLELE_FREQUENCY_FILE = "allele_frequencies.tsv"   # Sally's feature: level-1A allele frequencies
