# This file contains the functions needed for Final Project 1 in BIOINF 575
# Instructor: Cristina Mitrea Fall 2026
# Authors: Sally Alma'ani, Lauren Jeffery, Davis Sineath
#
# ---------------------------------------------------------------------------
# Part B - Sally Alma'ani
#   filter_associations   tasks 2 and 3
#   coverage_per_gene     task 3
#   plot_coverage         task 3
#   person_report         task 5 (uses C's parse_alleles and carrier_status)
#
# These functions accept either column naming:
#   - the raw PharmGKB names that read_pharmgkb / merge_chip_pharmgkb return now
#     ("Significance", "Gene", ...), or
#   - the task names ("SIGNIFICANCE", "GENE_SYMBOL", ...)
# so they keep working if the team renames columns later.
# ---------------------------------------------------------------------------
""" Additional features: 
      Sally Almaani: how many people carry a level-1A allele?
      Among 1,000 simulated people, what fraction carries at least one allele whose
      drug-response association has level 1A evidence? For each level-1A rsID, the
      population frequency of the effect allele (gnomAD) gives each person
      two copies drawn independently, carrier
      status uses carrier_status (like task 5) 
   
      read_allele_frequencies(path) -> {rsID: (ref, alt, alt_frequency)}          
      simulate_genotypes(frequencies, n_people=1000, seed=575) -> people x rsIDs   
      carriers_1a(simulated, evidence, parse_alleles, carrier_status) -> Series 
      estimate_carrier_fraction(frequencies, evidence, n_repeats=200) -> dict
      plot_simulation(counts, path) -> histogram of level-1A alleles per person  

   Lauren Jeffery:
   Question: Some genes are linked to increased toxicity of certain drugs, while others are linked to efficacy.
   Are there genes leading to mostly decreased effect in one or more drugs, and are they associated with toxicity? What about efficacy?
        Functions:
        get_clinvar_effect(map[rsid, gene, drug, direction of effect], clinical_variants[rsid, gene, drug, type]) > merged table (mapped_clinical)
            merged_table has columns [rsid, gene, drug, type, direction of effect]
            ex: get_clinvar_effect(["rs1","gene1","drug1","decreased"], ["rs1","gene1","drug1","toxicity"]) > ["rs1","gene1","drug1","toxicity","decreased"]
        effect_count("increased","decreased") > ({Gene:{increased: 1, decreased: 1}})
            for a given gene, count the number of increased and decreased effects.
        type_count("toxicity","efficacy") > ({Gene:{toxicity: 1, efficacy: 1}})
            Does the same thing as effect_count for type 
   
        Ultimate goal: for genes in files, calculate the fraction associated with decreased effect, save values over a
        certain threshold (>50%?), and report the fraction of toxicity vs. efficacy associated with said gene/drug.


   Davis Sineath:
        Parse the sentence field and compare to a persons report. Look for 
        "increase/decrease" in relation to a genotype. If the person's 
        genotype is implicated in a different response, mark it for 
        investigation. I will use 3 functions to accomplish this.
        
        parse_sentence(): will look for increase/decrease and a genotype
        in the sentence. If there is increase/decrease and a genotype it 
        will return genotype, effect.

        compare_to_consensus(): will check if the increase/decrease from the
        parse_sentence() matches the annotation consensus. If it does not 
        match the consensus it will get added to a dataframe for disagreeing 
        sentence and annotation consensus. 

        check_report(): will check if any of the disagreeing consensus variants
        and drugs are found on the person's report and flag them for investigation.
    
"""

import re
import os
import csv
import matplotlib.pyplot as plt
import pandas as pd

# raw PharmGKB name -> task name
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

CHIP_FILE= "data/23andme_v5_hg19_ref.txt.gz"
PHARMGKB_FILE = "data/var_drug_ann.tsv"
CLINVAR_FILE = "data/clinicalVariants.tsv"
GENOTYPES_FILE = "data/customer_genotypes.txt"

CHIP_COLNAMES = ['CHR', 'POS', 'dbSNP_ID', 'ALLELE']
MERGED_COLNAMES = [
        'dbSNP_ID', 
        'Gene',
        'Drug(s)', 
        'PMID', 
        'Phenotype Category', 
        'Significance', 
        'Is/Is Not associated', 
        'Direction of effect', 
        'Notes', 
        'Sentence', 
        'ALLELE_PharmGKB', 
        'ALLELE_23andme'
    ]

CLINVAR_COLNAMES = ["Variant","Gene","Type","Evidence","Drug","Phenotype"]
GENOTYPE_COLNAMES = ["rsid","chromosome","position","genotype"]

#Load
def read_chip(path, columns, col_rename_dict=None): 
    """ Return a DataFrame from a chip file
    
    Gets the DataFrame from a tsv file (path)
    with column names from columns. Use 
    col_rename_dict if renaming a column(s). 

    Author: Davis Sineath
    """
    try: 
        df = pd.read_csv(
                path, 
                sep='\t', 
                names = columns,
                header=None
                )
    except FileNotFoundError:
        raise FileNotFoundError("File does not exist.")

    if col_rename_dict: 
        df = df.rename(columns=col_rename_dict)

    return df

def read_pharmgkb(path, col_rename_dict=None): 
    """Return a DataFrame from the Annotation File
    
    Gets the DataFrame from a tsv file (path). 
    Use col_rename_dict if renaming a column(s).

    Author: Davis Sineath
    """
    try:
        df = pd.read_csv(
                path, 
                sep ='\t',
                quoting=csv.QUOTE_NONE
                )
    except FileNotFoundError:
        raise FileNotFoundError("File does not exist.")
    
    if col_rename_dict: 
            df = df.rename(columns=col_rename_dict)

    return df

def split_column(df, col):
    """
    For DataFrames that have a column that contain more than 1
    variant, split each variant (using ',' as the key) into 
    individual rows

    Author: Davis Sineath
    """

    if col not in df.columns: 
        raise KeyError("Column not in df.columns")

    df_copy = df.copy()
    df_copy[col] = df_copy[col].str.split(',')
    df_copy = df_copy.explode(col)
    return df_copy

def merge_chip_pharmgkb(
        chip, 
        pgx, 
        left_on, 
        right_on, 
        cols_to_keep): 
    """
    Merge two tables on left_on and right_on. It will keep the 
    columns in the cols_to_keep list.

    Author: Davis Sineath
    """
    if left_on not in chip.columns: 
        raise KeyError("left_on not in chip")
    if right_on not in pgx.columns: 
        raise KeyError("right_on not in columns")
    
    merged_df = pd.merge(
                chip, 
                pgx, 
                left_on=left_on, 
                right_on=right_on, 
                how="inner"
                )

    try: 
        merged_df = merged_df.loc[:, cols_to_keep]
    except KeyError: 
        raise KeyError("A value in cols_to_keep was not found")
    
    return merged_df.loc[:, cols_to_keep]


def _find_column(table, *names):
    """Return the first of `names` that is a column of `table`."""
    for name in names:
        if name in table.columns:
            return name
    raise KeyError(f"none of the columns {names} is in the table")


def _clean_text(series):
    """Lower case, no surrounding spaces, missing values as ''."""
    return series.fillna("").astype(str).str.strip().str.lower()


def filter_associations(table, category="efficacy"):
    """Keep the significant, positive associations of one phenotype category.

    A row is kept when
      - Significance is "yes",
      - Is/Is Not associated is exactly "Associated with" (not "Not associated with"),
      - Phenotype Category contains `category` ("Efficacy", "Dosage, Efficacy", ...).
    Case and surrounding spaces are ignored everywhere.

    Works on the raw PharmGKB table (task 3) and on the merged table (task 2).
    Returns a new table; the input is not changed.
    """
    significance = _clean_text(table[_find_column(table, "SIGNIFICANCE", "Significance")])
    associated = _clean_text(table[_find_column(table, "ASSOCIATED", "Is/Is Not associated")])
    phenotype = _clean_text(table[_find_column(table, "PHENOTYPE_CATEGORY", "Phenotype Category")])

    keep = (
        (significance == "yes")
        & (associated == "associated with")
        & phenotype.str.contains(category.strip().lower(), regex=False)
    )
    return table.loc[keep].copy()


def _one_variant_per_row(table, column):
    """One row per variant, without surrounding spaces.

    Handles both a text column ("rs1, rs2") and a column that split_column
    already turned into lists.
    """
    out = table.copy()
    values = out[column]
    if not values.map(lambda v: isinstance(v, list)).any():
        values = values.fillna("").astype(str).str.split(",")
    out[column] = values
    out = out.explode(column)
    out[column] = out[column].fillna("").astype(str).str.strip()
    return out

def read_clinical_variants(path):
    """
    Loading in clinical variants. Takes the path to a tsv file storing clinical data.


    Returns filtered: dataframe of columns variant (rsid), gene, evidence (level of evidence),
    and drug. 
    """
    try:
        df = pd.read_csv(
            path,
            sep="\t",
            header = None
            )
    except FileNotFoundError:
        raise FileNotFoundError("File does not exist.")
    
    if len(df.columns) != len(CLINVAR_COLNAMES):
        raise ValueError("File has the wrong number of columns.")

    df.columns = CLINVAR_COLNAMES #naming columns once # has been confirmed.

    filtered = df[df["Variant"].str.startswith("rs", na=False)] #filtering non-rsid values.
    filtered = split_column(filtered, "Drug")
    filtered = filtered[["Variant","Gene","Evidence","Drug"]] #selecting cols to keep
    return filtered

def carrier_status(input_statusA, input_statusB):
    """
    Make it so the reverse allele (GA rather than AG) is still considered a 
    carrier. also indicate whether genotypes match. 

    Carrier status yields a "yes". Non-carrier status yields a "no". 
    missing genotype or -- yields "no call"
    unknown = ALLELE_PharmGKB doesn't work.
    Used VSCode chat function to troubleshoot this function. Ghost suggestions enabled. 
    """
    if type(input_statusA) is not list:
        raise ValueError("Incorrect data type. Make sure your genotypes are lists.")
    if type(input_statusB) is not list:
        raise ValueError("Incorrect data type. Make sure your genotypes are lists.")

    input_statusA = [allele.upper() for allele in input_statusA]
    input_statusB = [allele.upper() for allele in input_statusB]

    if input_statusB == ["--"]:
        return "no call"
    elif any(allele in input_statusA for allele in input_statusB):
        return "yes"
    elif any(allele[::-1] in input_statusA for allele in input_statusB
        if all(char in "ACGT" for char in allele)):
        return "yes"
    elif any(char not in "ACGT" for allele in input_statusB for char in allele):
        return "unknown"
    else:
        return "no"

def read_genotypes(path):
    """
    Takes a file with rows rsid and genotype and returns dictionary
    {rsid: genotype}
    Sources: https://stackoverflow.com/questions/28679930/how-to-drop-rows-from-pandas-data-frame-that-contains-a-particular-string-in-a-p
    https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.to_dict.html
    https://pandas.pydata.org/docs/reference/api/pandas.read_csv.html
    """
    try:
        genotypes_file = pd.read_csv(
            path, 
            sep='\t', 
            comment="#"
            )
    except FileNotFoundError:
        raise FileNotFoundError("File does not exist.")

    if len(genotypes_file.columns) != len(GENOTYPE_COLNAMES):
        raise ValueError("File does not have the right number of columns.")

    genotypes_file.columns = GENOTYPE_COLNAMES #name here once # of columns has been confirmed.
    
    file_no_header = genotypes_file[~genotypes_file["rsid"].str.contains("#")] #drop header rows
    saved_cols = file_no_header.drop(columns="chromosome").drop(columns="position") #only save dict columns
    genotypes = dict(zip(saved_cols["rsid"],saved_cols["genotype"])) #make dictionary
    return genotypes

def strongest_evidence(map_table, clinical):
    """
    Takes mapped file (output of task 2, with cols dbSNP_ID, Gene, Drug(s), Direction of effect, Sentence,
    ALLELE_PharmGKB, ALLELE_23andme) and merges it with clinical variants w/ cols Variant (rsid only),
    level of evidence, and drug.

    Outputs table with only strong evidence sorted by strength of evidence.
    Sources:
    https://www.geeksforgeeks.org/pandas/merge-join-two-dataframes-on-multiple-columns-in-pandas/
    https://www.reddit.com/r/learnpython/comments/1dle3a2/panda_filter_multiple_columns_by_multiple_values/
    https://www.tutorialspoint.com/article/python-pandas-remove-leading-and-trailing-whitespace-from-more-than-one-column
    https://www.geeksforgeeks.org/python/python-pandas-dataframe-empty/

    Also used VSCode chat function to troubleshoot this function. Ghost suggestions enabled.
    """
    if len(clinical.columns) != 4:
        raise ValueError("Wrong number of columns in clinical variants file. Is that the right file?")

    map_table_copy = map_table.copy()
    map_table_clean = split_column(map_table_copy, "Drug(s)")
    
    #map_table_clean["Drug(s)"] = map_table_clean["Drug(s)"].str.strip() #cleaning input to be safe
    
    clinical_kept = clinical[["Variant","Evidence","Drug"]] #saving clinvar cols needed

    merged_df = pd.merge(
        map_table_clean,
        clinical_kept,
        left_on=["dbSNP_ID","Drug(s)"],
        right_on=["Variant","Drug"],
        how="inner"
    )

    if merged_df.empty:
        raise ValueError("Merged dataframe is empty. Make sure inputs have matching values in matched columns.")

    kept_evidence = ["1A","1B","2A","2B"]
    filtered_merged = merged_df[merged_df["Evidence"].isin(kept_evidence)]
    filtered_sorted = filtered_merged.sort_values("Evidence")

    kept_cols = ["dbSNP_ID",
                 "Gene",
                 "Drug(s)",
                 "Direction of effect",
                 "Sentence",
                 "ALLELE_PharmGKB",
                 "Evidence"]
    
    return filtered_sorted[kept_cols]

#ANALYSIS
def coverage_per_gene(pgx_efficacy, chip):
    """For each gene: how many of its PharmGKB rsIDs the chip measures (task 3).

    pgx_efficacy: PharmGKB annotations after filter_associations (start from
                  var_drug_ann.tsv, not from the merged table).
    chip:         the chip table, with a dbSNP_ID column.

    Haplotypes (CYP2D6*4) and other non-rsID names are dropped; each rsID is
    counted once per gene, however many publications report it. A row that lists
    several genes ("APOC1, APOE") is kept as PharmGKB lists it.

    Returns GENE_SYMBOL, RSIDS_PHARMGKB, RSIDS_ON_CHIP, FRACTION_ON_CHIP,
    largest RSIDS_PHARMGKB first (ties: more on the chip first, then by name).
    """
    variant_col = _find_column(pgx_efficacy, "Variant/Haplotypes", "dbSNP_ID")
    gene_col = _find_column(pgx_efficacy, "Gene", "GENE_SYMBOL")

    variants = _one_variant_per_row(pgx_efficacy[[gene_col, variant_col]], variant_col)
    variants[gene_col] = variants[gene_col].fillna("").astype(str).str.strip()

    is_rsid = variants[variant_col].str.match(RSID_PATTERN)
    has_gene = variants[gene_col] != ""
    pairs = (
        variants.loc[is_rsid & has_gene, [gene_col, variant_col]]
        .drop_duplicates()
        .rename(columns={gene_col: "GENE_SYMBOL", variant_col: "dbSNP_ID"})
    )

    chip_ids = set(chip["dbSNP_ID"].astype(str).str.strip())
    pairs["ON_CHIP"] = pairs["dbSNP_ID"].isin(chip_ids)

    coverage = (
        pairs.groupby("GENE_SYMBOL")
        .agg(RSIDS_PHARMGKB=("dbSNP_ID", "size"), RSIDS_ON_CHIP=("ON_CHIP", "sum"))
        .reset_index()
    )
    coverage["RSIDS_ON_CHIP"] = coverage["RSIDS_ON_CHIP"].astype(int)
    coverage["FRACTION_ON_CHIP"] = (
        coverage["RSIDS_ON_CHIP"] / coverage["RSIDS_PHARMGKB"]
    ).round(3)

    return coverage.sort_values(
        ["RSIDS_PHARMGKB", "RSIDS_ON_CHIP", "GENE_SYMBOL"],
        ascending=[False, False, True],
    ).reset_index(drop=True)

def person_report(evidence, genotypes, parse_alleles, carrier_status):
    """The person's genotype and carrier status for each row of task 4 (task 5).

    evidence:       the task 4 table (dbSNP_ID, GENE_SYMBOL, DRUG_NAME, LEVEL,
                    DIRECTION, ALLELE_PharmGKB, ...).
    genotypes:      {rsID: genotype} from read_genotypes.
    parse_alleles,
    carrier_status: C's functions, passed in so this works as soon as they exist:
                    carrier_status(genotype, parse_alleles(allele)) -> "yes" / "no" /
                    "no call" / "unknown".

    A rsID missing from the person's file gets GENOTYPE "--" (no call).
    """
    report = evidence.copy()
    report["Genotype"] = [
        str(genotypes.get(str(rsid).strip(), "--")).strip() or "--"
        for rsid in report["dbSNP_ID"]
    ]
    report["Carrier"] = [
        carrier_status(list(genotype), parse_alleles(str(allele)))
        for genotype, allele in zip(report["Genotype"], report["ALLELE_PharmGKB"])
    ]
    columns = ["dbSNP_ID","Gene", "Genotype","Drug(s)","Evidence","Direction of effect", "Carrier"]
    return report[columns]

def parse_alleles(input_string):
    """
    Split up alleles. I sure hope they're all formatted the same way. 
    source: https://stackoverflow.com/questions/8270092/remove-all-whitespace-in-a-string

    Ghost suggestions enabled in VSCode.
    """
    if type(input_string) is not str:
        raise ValueError("Allele input must be a string.")
    
    split_string = input_string.upper().strip().replace(" ","") 
    split_string = split_string.split("+")
    if "+" in split_string:
                raise ValueError("Split failed. Check input.")
    return split_string

#PLOT
def plot_coverage(coverage, path, top_n=15):
    """Bar plot of RSIDS_PHARMGKB and RSIDS_ON_CHIP for the top_n genes (task 3).

    Horizontal bars so the gene names stay readable; the gene with the most
    rsIDs is at the top. Saves the figure to `path` and returns it.
    """
    top = coverage.sort_values("RSIDS_PHARMGKB", ascending=False).head(top_n)
    top = top.iloc[::-1]  # barh draws from the bottom up

    positions = range(len(top))
    height = 0.38
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(top) + 1.6))
    ax.barh([p + height / 2 for p in positions], top["RSIDS_PHARMGKB"],
            height=height, color="#2a78d6", label="rsIDs in PharmGKB")
    ax.barh([p - height / 2 for p in positions], top["RSIDS_ON_CHIP"],
            height=height, color="#eb6834", label="rsIDs on the 23andme chip")

    for p, (total, on_chip) in enumerate(zip(top["RSIDS_PHARMGKB"], top["RSIDS_ON_CHIP"])):
        ax.text(total + 0.3, p + height / 2, str(total), va="center", fontsize=8, color="#444444")
        ax.text(on_chip + 0.3, p - height / 2, str(on_chip), va="center", fontsize=8, color="#444444")

    ax.set_yticks(list(positions))
    ax.set_yticklabels(top["GENE_SYMBOL"])
    ax.set_xlabel("Number of rsIDs (significant efficacy associations)")
    ax.set_title(f"Chip coverage of PharmGKB efficacy variants, top {len(top)} genes")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return fig


###LJ Feature:
def get_clinvar_effect(mapped_file, clinvar_file_path):
    """Take mapped file + clinvar file and merge into a table with columns:
        rsID,
        Gene,
        Direction of effect,
        Type
    """
    #re-reading clinvar file because read_clinical_variants drops the Type col, 
    #which I need.
    try:
        clinvar_file = pd.read_csv(
            clinvar_file_path,
            sep="\t",
            names=CLINVAR_COLNAMES,
            header=None
        )
    except FileNotFoundError:
        raise FileNotFoundError("Clinical variant file does not exist.")

    if len(clinvar_file.columns) != len(CLINVAR_COLNAMES):
        raise ValueError("Clinical variant file has the wrong number of columns.")
    
    clinvar_file_kept = clinvar_file[["Variant","Type"]]

    #merging mapped file + clinical variants file w/ type
    mapped_clinical_long = pd.merge(
        mapped_file,
        clinvar_file_kept,
        left_on= "dbSNP_ID",
        right_on = "Variant",
        how= "inner"
    )

    #dropping unneeded cols + getting one gene per row
    mapped_clinical = mapped_clinical_long[["dbSNP_ID","Gene","Drug(s)","Direction of effect","Type"]]
    mapped_clinical = split_column(mapped_clinical, "Gene")
    return mapped_clinical

def make_percent_dicts(mapped_clinical):
    """
    Take the merged mapped + clinical variant table and output 3 dictionaries:
        percent_decreased_effect_dict: for each unique gene that has been linked to a decreased
        effect any # of times, the proportion of times it is linked to decreased effect in the table. 
        percent_toxicity dict: for each unique gene, the proportion of times it is linked to type: toxicity.
        percent_efficacy dict: for each unique gene, the proportion of times it is linked to type: efficacy.
    Sources: https://stackoverflow.com/questions/77814518/how-do-i-add-a-list-of-keys-without-valuesor-a-single-value-to-an-existing-dic
    https://stackoverflow.com/questions/50505784/convert-a-pandas-dataframe-with-repetitive-keys-to-a-dictionary
    """

    if len(mapped_clinical.columns) != 5:
        raise ValueError("Wrong number of columns in mapped_clinical. Did you use the right table?")

    if "Direction of effect" not in mapped_clinical.columns:
        raise ValueError("Critical column /Direction of effect/ is not in mapped_clinical. Did you use the right table?")
    
    #clean cols because I re-read the clinvar file
    mapped_clinical["Gene"] = mapped_clinical["Gene"].str.strip()
    mapped_clinical["Direction of effect"] = mapped_clinical["Direction of effect"].str.strip()
    mapped_clinical["Type"] = mapped_clinical["Type"].str.strip()

    #get dictionaries {Gene:[all direction of effect reports]} and {Gene:[All type reports]}
    effect_counts = mapped_clinical.groupby("Gene")["Direction of effect"].apply(list).to_dict()
    type_counts = mapped_clinical.groupby("Gene")["Type"].apply(list).to_dict()

    #create empty dictionaries
    percent_decreased_effect_dict = {}
    percent_toxicity_dict = {}
    percent_efficacy_dict = {}

    #create dictionary {Gene: % of direction of effect reports that are "decreased"}
    for gene in effect_counts:
        decreased_count = effect_counts[gene].count("decreased")
        percent_decreased_effect = round((decreased_count / (len(effect_counts[gene])) * 100),2)
        if percent_decreased_effect > 50:
            percent_decreased_effect_dict[gene] = percent_decreased_effect

    #create dictionaries {Gene: % of type reports that are "toxicity"} and {Gene: % of type reports that are "efficacy"}
    for gene in type_counts:
        toxicity_count = type_counts[gene].count("Toxicity")
        efficacy_count = type_counts[gene].count("Efficacy")
        percent_toxicity_dict[gene] = round((toxicity_count / (len(type_counts[gene])) * 100),2)
        percent_efficacy_dict[gene] = round((efficacy_count / (len(type_counts[gene])) * 100),2)
                
    return percent_decreased_effect_dict, percent_toxicity_dict, percent_efficacy_dict

def make_assoc_table(pct_decreased_effect_dict, pct_toxicity_dict, pct_efficacy_dict):
    """
    Make a table from dictionaries listing % reports showing decreased effect for a gene,
    % reports of toxicity of drugs associated with a gene, and % of reports of modified
    efficacy of drugs associated with a gene. 

    Add a column to the table indicating whether the gene is more associated with toxicity
    or efficacy effects. Report the table and the proportion of each association. Ties are 
    indicated. 

    Sources: https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.transpose.html <- manipulating DF
    https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.sort_values.html?highlight=sort_values <- sorting values
    https://www.geeksforgeeks.org/python/python-test-for-empty-dictionary-value-list/ <- error handling
    """
    shared_keys = set(pct_decreased_effect_dict.keys()) & set(pct_toxicity_dict.keys())
    if len(shared_keys) == 0:
        raise ValueError("pct_decreased_effect_dict does not match pct_toxicity_dict. Make sure all dictionaries come from the same mapped_clinical table. .")
    if len(pct_toxicity_dict) != len(pct_efficacy_dict):
        raise ValueError("pct_toxicity_dictionary does not match pct_efficacy_dictionary. Make sure all dictionaries come from the same mapped_clinical table.")
    
    assoc_dict = {}

    #adding values to new col: indicating whether gene is more assoc w/ toxicity or efficacy
    for gene in pct_decreased_effect_dict:
        if pct_toxicity_dict[gene] > pct_efficacy_dict[gene]:
            assoc_dict[gene] = "Assoc_toxicity"
        if pct_toxicity_dict[gene] < pct_efficacy_dict[gene]:
            assoc_dict[gene] = "Assoc_efficacy"
        if pct_toxicity_dict[gene] == pct_efficacy_dict[gene]:
            assoc_dict[gene] = "Tied"

    #make type effect table
    type_effect_table = pd.DataFrame([pct_decreased_effect_dict,
                                      pct_toxicity_dict,
                                      pct_efficacy_dict,
                                      assoc_dict]).transpose().dropna().set_axis(["pct_decrease",
                                                                                 "pct_toxicity",
                                                                                 "pct_efficacy",
                                                                                 "association"],
                                                                                 axis="columns")

    #report what proportion of decreased-effect genes are assoc w efficacy, toxicity, tied
    proportions_each_type = type_effect_table["association"].value_counts(normalize=True)
    return type_effect_table, proportions_each_type

# Davis' Features
def parse_sentence(sentence):
    """
    Extract associated alleles and the direction of response
    from an annotation sentence
    
    Regular expression searches formated using Codex.

    Author: Davis Sineath 
    """
    if type(sentence) is not str:
        raise ValueError("Sentence must be a string.")

    # First try to find "genotype" then the allele string
    allele_match = re.search(
        r"\bgenotypes?\s+([ACGT]+(?:\s*\+\s*[ACGT]+)*)\b",
        sentence[:25], # Hacky but assumes the allele of interest is mentioned first
        re.IGNORECASE
    )
    # if "genotype" did not yield results, try "allele"
    if allele_match is None:
        allele_match = re.search(
                r"\ballele?\s+([ACGT]+(?:\s*\+\s*[ACGT]+)*)\b",
                sentence[:25],
                re.IGNORECASE
            )

    direction_match = re.search(
        r"\b(increased|decreased)\b",
        sentence,
        re.IGNORECASE
    )

    alleles = allele_match.group(1) if allele_match else None
    direction = direction_match.group(1).lower() if direction_match else None

    return alleles, direction 

def compare_sentence_consensus(evidence, sentence_col, allele_col='ALLELE_PharmGKB'):
    """
    For every entry in the evidence report, we check if the sentence mentions an 
    allele increasing or decreasing. If the direction does not match the consensus 
    we output the evidence row with what the parser found for genotype and direction.

    Returns: 

    All columns of evidence table plus parsed allele and parsed genotype for directions
    that disagree. 

    Author: Davis Sineath
    """
    sentence_parsed = evidence.copy()
    sentence_parsed[['parsed allele', 'parsed direction']] = (
        evidence[sentence_col].apply(parse_sentence).apply(pd.Series))

    allele_no_match = (
            sentence_parsed[allele_col] != sentence_parsed['parsed allele']
    )

    direction_mismatch = (
        sentence_parsed['Direction of effect'] != sentence_parsed['parsed direction']
    )

    mismatched_rows = sentence_parsed.loc[allele_no_match|direction_mismatch]
    return mismatched_rows


#main()
def main(in_dir, out_dir):
    #task 1: on the chip
    chip = read_chip(in_dir+CHIP_FILE, CHIP_COLNAMES, {'ALLELE': 'ALLELE_23andme'})
    pharmgkb = read_pharmgkb(in_dir+PHARMGKB_FILE, {'Alleles': 'ALLELE_PharmGKB'})
    vars_split_pharmgkb = split_column(pharmgkb, 'Variant/Haplotypes')
    merged = merge_chip_pharmgkb(chip, vars_split_pharmgkb, "dbSNP_ID", "Variant/Haplotypes", MERGED_COLNAMES)

    #task 2: drug efficacy
    eff = filter_associations(merged)
    eff_filt = eff[["dbSNP_ID","Gene","Drug(s)","Direction of effect","Sentence","ALLELE_PharmGKB","ALLELE_23andme"]]
    eff_filt.to_csv(out_dir+'23andme_PharmGKB_map.tsv', sep='\t', index=False)

    #task 3: what the chip misses
    pgx_eff = pd.read_csv(in_dir+PHARMGKB_FILE, sep='\t', quoting=csv.QUOTE_NONE)
    cov = coverage_per_gene(pgx_eff, chip)
    cov.to_csv(out_dir+'23andme_PharmGKB_coverage.tsv', sep='\t', index=False)
    plot_coverage(cov, 'project1_coverage.png')

    #part 4: strongest evidence
    clinvar = read_clinical_variants(in_dir+CLINVAR_FILE)
    strong_ev = strongest_evidence(eff, clinvar)
    strong_ev.to_csv(out_dir+'23andme_PharmGKB_evidence.tsv', sep='\t', index=False)

    #part 5: A person's report
    genotypes = read_genotypes(GENOTYPES_FILE)
    report = person_report(strong_ev,genotypes,parse_alleles,carrier_status)
    report.to_csv(out_dir+'23andme_PharmGKB_report.tsv', sep='\t', index=False)

    # Davis Feature
    mismatched_rows = compare_sentence_consensus(strong_ev, 'Sentence')
    mismatched_rows.to_csv(out_dir+'23andme_PharmGKB_evidence_sentence_disagreement.tsv', sep='\t', index=False)

    print("ran")

####FEATURES MAIN
def run_LJ_feature(in_dir, out_dir):
    CLINVAR_COLNAMES = ["Variant","Gene","Type","Evidence","Drug","Phenotype"]
    CLINVAR_FILE = in_dir+"/clinicalVariants.tsv"
    pharm = read_pharmgkb(PHARMGKB_FILE, {'Alleles': 'ALLELE_PharmGKB'})
    chip = read_chip(CHIP_FILE, CHIP_COLNAMES, {'ALLELE': 'ALLELE_23andme'})
    merged=merge_chip_pharmgkb(chip,pharm, "dbSNP_ID", "Variant/Haplotypes", MERGED_COLNAMES)
    mapped=filter_associations(merged)
    mapped_clinical= get_clinvar_effect(mapped_file=mapped,clinvar_file_path="data/clinicalVariants.tsv")
    pct_decreased,pct_toxic,pct_effic = make_percent_dicts(mapped_clinical)
    type_effect_table,proportion=make_assoc_table(pct_decreased,pct_toxic,pct_effic)
    print(proportion)
    type_effect_table.to_csv(out_dir+"Decreased_genes_assoc_toxicity.csv",sep='\t', index=False)
    print("ran")


if __name__ == "__main__":
    main("./","")
    run_LJ_feature("./","")
    


####TESTS

###TESTS
#Sources: https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.sample.html <-
# used to generate test data from given data files

TEST_MAPPED_FILE = pd.DataFrame({"dbSNP_ID" : ["rstest_variantA", "rstest_variantB", "rstest_variantC"],
                                 "Gene" : ["test_geneA", "test_geneB","test_geneC"],
                                 "Drug(s)" : ["test_drugA","test_drugB","test_drugC"],
                                 "Direction of effect" : ["increased","increased","increased"],
                                 "Sentence" : ["a","a","a"],
                                 "ALLELE_PharmGKB" : ["a","a","a"],
                                 "ALLELE_23andme" : ["a","a","t"]
                                 })
TEST_CLINVAR_FILE = pd.DataFrame({"Variant" : ["rstest_variantA", "rstest_variantB", "rstest_variantC"],
                                        "Gene" : ["test_geneA", "test_geneB","test_geneC"],
                                        "Evidence" : ["1A","1A","2B"],
                                        "Drug" : ["test_drugA","test_drugB","test_drugC"],
                                        })
TEST_MERGED_MAP_CLINVAR = pd.DataFrame({"dbSNP_ID" : ["rstest1","rstest2","rstest3","rstest4","rstest5"],
                                     "Gene" : ["geneA","geneA","geneB","geneC","geneD"],
                                     "Drug(s)" : ["drugA","drugB","drugC","drugD","drugE"],
                                     "Direction of effect" : ["decreased","increased","decreased","decreased","increased"],
                                     "Type" : ["Toxicity","Efficacy","Toxicity","Efficacy","Efficacy"]
                                     })

COLS_FOR_STRONGEST_EV = ["dbSNP_ID", "GENE_SYMBOL", 
                         "DRUG_NAME", "LEVEL", 
                         "DIRECTION", "ALLELE_PharmGKB", 
                         "SENTENCE"]

tmp_path = os.getcwd()+"/tmp/"
print(tmp_path)
tmp_dir = os.makedirs(tmp_path, exist_ok=True)

def test_parse_alleles():
    test_allele = "AA + GG"
    test_output = parse_alleles(test_allele)
    assert test_output == ["AA","GG"]

def test_parse_alleles_accepts_case_mismatch():
    test_allele = "AA + ag"
    test_output = parse_alleles(test_allele)
    assert test_output == ["AA","AG"]

def test_strongest_ev_loads_cols():
    test_strongest_ev = strongest_evidence(TEST_MAPPED_FILE,TEST_CLINVAR_FILE)
    assert len(test_strongest_ev.columns) == len(COLS_FOR_STRONGEST_EV)

def test_strongest_ev_order(TEST_MAPPED_FILE, TEST_CLINVAR_FILE):
    test_strongest_ev = strongest_evidence(TEST_MAPPED_FILE,TEST_CLINVAR_FILE)
    assert test_strongest_ev["Evidence"].iloc[1] == "1A"

def test_carrier_status_works():
    test_result = carrier_status("GA","AG")
    assert test_result == "yes"

def test_carrier_status_identifies_failure():
    test_result = carrier_status("GA","--")
    assert test_result == "no call"

def test_read_clinvar_loads_cols(tmp_path):
    small_clinvar = write_clinvar_file(tmp_path, ["rstestvariant_A\ttestgene_A\tToxicity\t1A\ttestdrug_A\tneoplasms"])
    small_read = read_clinical_variants(small_clinvar)
    assert len(small_read.columns) == 4

def test_read_clinvar_one_drug_per_line(tmp_path):
    small_clinvar = write_clinvar_file(tmp_path, ["rstestvariant_A\ttestgene_A\tToxicity\t1A\ttestdrug_A\tneoplasms"])
    small_read = read_clinical_variants(small_clinvar)
    assert "," not in small_read["Drug"]

def test_read_genotypes_returns_dict(tmp_path):
    small_genotype = write_genotype_file(tmp_path, ["rsid1\tX\t10000\tAA"])
    small_read = read_genotypes(small_genotype)
    assert type(small_read) == dict

def test_read_genotypes_removes_header(tmp_path):
    small_genotype = write_genotype_file(tmp_path, ["rsid1\tX\t10000\tAA"])
    small_read = read_genotypes(small_genotype)
    assert "#" not in small_read

def test_get_clinvar_effect_loads_cols(tmp_path):
    write_clinvar_file(tmp_path, ["rstestvariant_A\ttestgene_A\tToxicity\t1A\ttestdrug_A\tneoplasms"])
    test_merge = get_clinvar_effect(TEST_MAPPED_FILE,tmp_path+"clinvar.tsv")
    assert len(test_merge.columns) == 5

def test_get_clinvar_splits_cols(tmp_path):
    write_clinvar_file(tmp_path, ["rstestvariant_A\ttestgene_A\tToxicity\t1A\ttestdrug_A,testdrug_B\tneoplasms"])
    test_merge = get_clinvar_effect(TEST_MAPPED_FILE,tmp_path+"clinvar.tsv")
    assert "," not in test_merge["Drug(s)"]

def test_percent_dicts_counts_right():
    test_dict_decreased, test_dict_toxic, test_dict_effic = make_percent_dicts(TEST_MERGED_MAP_CLINVAR)
    assert test_dict_decreased["geneA"] == 50.0

def test_percent_dicts_only_takes_decreased():
    test_dict_decreased, test_dict_toxic, test_dict_effic = make_percent_dicts(TEST_MERGED_MAP_CLINVAR)
    assert "geneE" not in test_dict_decreased.keys()

def test_make_assoc_table_loads_cols():
    test_decrease_dict = {"geneA":100.0, "geneB":60.0, "geneC":40.0, "geneD":70.0}
    test_toxicity_dict = {"geneA":50.0, "geneB":100.0, "geneC":0.0, "geneD":70.0}
    test_efficacy_dict = {"geneA":50.0, "geneB":100.0, "geneC":60.0, "geneD":10.0}
    test_assoc_table,prop = make_assoc_table(test_decrease_dict,test_toxicity_dict,test_efficacy_dict)
    assert len(test_assoc_table.columns) == 4

def test_make_assoc_table_counts_ties():
    test_decrease_dict = {"geneA":100.0, "geneB":60.0, "geneC":40.0, "geneD":70.0}
    test_toxicity_dict = {"geneA":50.0, "geneB":100.0, "geneC":0.0, "geneD":70.0}
    test_efficacy_dict = {"geneA":50.0, "geneB":100.0, "geneC":60.0, "geneD":10.0}
    test_assoc_table,prop = make_assoc_table(test_decrease_dict,test_toxicity_dict,test_efficacy_dict)
    assert "Tied" in test_assoc_table["association"].values()

def test_mismatched_alleles():
    test_evidence = pd.DataFrame(
        {
            "dbSNP_ID": "rs4149056",
            "Gene": "SLCO1B1",
            "Drug(s)": "fluvastatin",
            "Direction of effect": "increased",
            "Sentence": "Genotype G is associated with increased response to fluvastatin as compared to genotypes CC + CT.", 
            "ALLELE_PharmGKB": "TT", 
            "Evidence": "1A"
        }, 
        index=["dbSNP_ID"]
    )	
    mismatched_rows = compare_sentence_consensus(test_evidence, 'Sentence')

    assert len(mismatched_rows) == 1
    assert mismatched_rows["parsed allele"].iloc[0] == "G"
    assert mismatched_rows["ALLELE_PharmGKB"].iloc[0] == "TT"

def test_mismatched_directions():
    test_evidence = pd.DataFrame(
        {
            "dbSNP_ID": "rs4149056",
            "Gene": "SLCO1B1",
            "Drug(s)": "fluvastatin",
            "Direction of effect": "increased",
            "Sentence": "Genotype TT is associated with decreased response to fluvastatin as compared to genotypes CC + CT.", 
            "ALLELE_PharmGKB": "TT", 
            "Evidence": "1A"
        }, 
        index=["dbSNP_ID"]
    )	
    mismatched_rows = compare_sentence_consensus(test_evidence, 'Sentence')

    assert len(mismatched_rows) == 1
    assert mismatched_rows["parsed direction"].iloc[0] == "decreased"
    assert mismatched_rows["Direction of effect"].iloc[0] == "increased"
















##########################################################PRIOR FORMAT TEMP STORAGE


# # Part A
# def read_chip(path): 
#     """Return a DataFrame from a chip file"""
#     df = pd.read_csv(
#             path, 
#             sep='\t', 
#             names = ['CHR', 'POS', 'dbSNP_ID', 'ALLELE'],
#             header=None
#             )
#     df = df.rename(columns={'ALLELE': 'ALLELE_23andme'})
#     return df

# def read_pharmgkb(path): 
#     """Return a DataFrame from the Annotation File"""
#     df = pd.read_csv(
#             path, 
#             sep ='\t',
#             quoting=csv.QUOTE_NONE
#             )
#     df = df.rename(columns={'Alleles': 'ALLELE_PharmGKB'})
#     return df

# def split_column(df, col):
#     """
#     For DataFrames that have a column that contain more than 1
#     variant, split each variant (using ',' as the key) into 
#     individual rows
#     """
#     df[col] = df[col].str.split(',')
#     df = df.explode(col)
#     return df

# def merge_chip_pharmgkb(chip, pgx): 
#     """
#     Merge the Chip Table with the Annotation table on the
#     dsSNP_ID/Variant. It will keep the following columns: 
#     dbSNP_ID, GENE_SYMBOL, DRUG_NAME, PMID, PHENOTYPE_CATEGORY, 
#     SIGNIFICANCE, ASSOCIATED, DIRECTION, NOTES, SENTENCE, 
#     ALLELE_PharmGKB, and ALLELE_23andme.
#     """
#     merged_df = pd.merge(
#                 chip, 
#                 pgx, 
#                 left_on="dbSNP_ID", 
#                 right_on="Variant/Haplotypes", 
#                 how="inner"
#                 )

#     cols_to_keep = [
#         'dbSNP_ID', 
#         'Gene',
#         'Drug(s)', 
#         'PMID', 
#         'Phenotype Category', 
#         'Significance', 
#         'Is/Is Not associated', 
#         'Direction of effect', 
#         'Notes', 
#         'Sentence', 
#         'ALLELE_PharmGKB', 
#         'ALLELE_23andme'
#     ]
    
#     return merged_df.loc[:, cols_to_keep]


# def _find_column(table, *names):
#     """Return the first of `names` that is a column of `table`."""
#     for name in names:
#         if name in table.columns:
#             return name
#     raise KeyError(f"none of the columns {names} is in the table")


# def _clean_text(series):
#     """Lower case, no surrounding spaces, missing values as ''."""
#     return series.fillna("").astype(str).str.strip().str.lower()


# def filter_associations(table, category="efficacy"):
#     """Keep the significant, positive associations of one phenotype category.

#     A row is kept when
#       - Significance is "yes",
#       - Is/Is Not associated is exactly "Associated with" (not "Not associated with"),
#       - Phenotype Category contains `category` ("Efficacy", "Dosage, Efficacy", ...).
#     Case and surrounding spaces are ignored everywhere.

#     Works on the raw PharmGKB table (task 3) and on the merged table (task 2).
#     Returns a new table; the input is not changed.
#     """
#     significance = _clean_text(table[_find_column(table, "SIGNIFICANCE", "Significance")])
#     associated = _clean_text(table[_find_column(table, "ASSOCIATED", "Is/Is Not associated")])
#     phenotype = _clean_text(table[_find_column(table, "PHENOTYPE_CATEGORY", "Phenotype Category")])

#     keep = (
#         (significance == "yes")
#         & (associated == "associated with")
#         & phenotype.str.contains(category.strip().lower(), regex=False)
#     )
#     return table.loc[keep].copy()


# def _one_variant_per_row(table, column):
#     """One row per variant, without surrounding spaces.

#     Handles both a text column ("rs1, rs2") and a column that split_column
#     already turned into lists.
#     """
#     out = table.copy()
#     values = out[column]
#     if not values.map(lambda v: isinstance(v, list)).any():
#         values = values.fillna("").astype(str).str.split(",")
#     out[column] = values
#     out = out.explode(column)
#     out[column] = out[column].fillna("").astype(str).str.strip()
#     return out


# def coverage_per_gene(pgx_efficacy, chip):
#     """For each gene: how many of its PharmGKB rsIDs the chip measures (task 3).

#     pgx_efficacy: PharmGKB annotations after filter_associations (start from
#                   var_drug_ann.tsv, not from the merged table).
#     chip:         the chip table, with a dbSNP_ID column.

#     Haplotypes (CYP2D6*4) and other non-rsID names are dropped; each rsID is
#     counted once per gene, however many publications report it. A row that lists
#     several genes ("APOC1, APOE") is kept as PharmGKB lists it.

#     Returns GENE_SYMBOL, RSIDS_PHARMGKB, RSIDS_ON_CHIP, FRACTION_ON_CHIP,
#     largest RSIDS_PHARMGKB first (ties: more on the chip first, then by name).
#     """
#     variant_col = _find_column(pgx_efficacy, "Variant/Haplotypes", "dbSNP_ID")
#     gene_col = _find_column(pgx_efficacy, "Gene", "GENE_SYMBOL")

#     variants = _one_variant_per_row(pgx_efficacy[[gene_col, variant_col]], variant_col)
#     variants[gene_col] = variants[gene_col].fillna("").astype(str).str.strip()

#     is_rsid = variants[variant_col].str.match(RSID_PATTERN)
#     has_gene = variants[gene_col] != ""
#     pairs = (
#         variants.loc[is_rsid & has_gene, [gene_col, variant_col]]
#         .drop_duplicates()
#         .rename(columns={gene_col: "GENE_SYMBOL", variant_col: "dbSNP_ID"})
#     )

#     chip_ids = set(chip["dbSNP_ID"].astype(str).str.strip())
#     pairs["ON_CHIP"] = pairs["dbSNP_ID"].isin(chip_ids)

#     coverage = (
#         pairs.groupby("GENE_SYMBOL")
#         .agg(RSIDS_PHARMGKB=("dbSNP_ID", "size"), RSIDS_ON_CHIP=("ON_CHIP", "sum"))
#         .reset_index()
#     )
#     coverage["RSIDS_ON_CHIP"] = coverage["RSIDS_ON_CHIP"].astype(int)
#     coverage["FRACTION_ON_CHIP"] = (
#         coverage["RSIDS_ON_CHIP"] / coverage["RSIDS_PHARMGKB"]
#     ).round(3)

#     return coverage.sort_values(
#         ["RSIDS_PHARMGKB", "RSIDS_ON_CHIP", "GENE_SYMBOL"],
#         ascending=[False, False, True],
#     ).reset_index(drop=True)


# def plot_coverage(coverage, path, top_n=15):
#     """Bar plot of RSIDS_PHARMGKB and RSIDS_ON_CHIP for the top_n genes (task 3).

#     Horizontal bars so the gene names stay readable; the gene with the most
#     rsIDs is at the top. Saves the figure to `path` and returns it.
#     """
#     top = coverage.sort_values("RSIDS_PHARMGKB", ascending=False).head(top_n)
#     top = top.iloc[::-1]  # barh draws from the bottom up

#     positions = range(len(top))
#     height = 0.38
#     fig, ax = plt.subplots(figsize=(8, 0.45 * len(top) + 1.6))
#     ax.barh([p + height / 2 for p in positions], top["RSIDS_PHARMGKB"],
#             height=height, color="#2a78d6", label="rsIDs in PharmGKB")
#     ax.barh([p - height / 2 for p in positions], top["RSIDS_ON_CHIP"],
#             height=height, color="#eb6834", label="rsIDs on the 23andme chip")

#     for p, (total, on_chip) in enumerate(zip(top["RSIDS_PHARMGKB"], top["RSIDS_ON_CHIP"])):
#         ax.text(total + 0.3, p + height / 2, str(total), va="center", fontsize=8, color="#444444")
#         ax.text(on_chip + 0.3, p - height / 2, str(on_chip), va="center", fontsize=8, color="#444444")

#     ax.set_yticks(list(positions))
#     ax.set_yticklabels(top["GENE_SYMBOL"])
#     ax.set_xlabel("Number of rsIDs (significant efficacy associations)")
#     ax.set_title(f"Chip coverage of PharmGKB efficacy variants, top {len(top)} genes")
#     ax.spines[["top", "right"]].set_visible(False)
#     ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
#     ax.set_axisbelow(True)
#     ax.legend(loc="lower right", frameon=False)
#     fig.tight_layout()
#     fig.savefig(path, dpi=150)
#     plt.close(fig)
#     return fig


# def person_report(evidence, genotypes, parse_alleles, carrier_status):
#     """The person's genotype and carrier status for each row of task 4 (task 5).

#     evidence:       the task 4 table (dbSNP_ID, GENE_SYMBOL, DRUG_NAME, LEVEL,
#                     DIRECTION, ALLELE_PharmGKB, ...).
#     genotypes:      {rsID: genotype} from read_genotypes.
#     parse_alleles,
#     carrier_status: C's functions, passed in so this works as soon as they exist:
#                     carrier_status(genotype, parse_alleles(allele)) -> "yes" / "no" /
#                     "no call" / "unknown".

#     A rsID missing from the person's file gets GENOTYPE "--" (no call).
#     """
#     report = evidence.copy()
#     report["GENOTYPE"] = [
#         str(genotypes.get(str(rsid).strip(), "--")).strip() or "--"
#         for rsid in report["dbSNP_ID"]
#     ]
#     report["CARRIER"] = [
#         carrier_status(genotype, parse_alleles(str(allele)))
#         for genotype, allele in zip(report["GENOTYPE"], report["ALLELE_PharmGKB"])
#     ]
#     #columns = ["dbSNP_ID", "GENE_SYMBOL", "DRUG_NAME", "LEVEL", "DIRECTION",
#     #           "ALLELE_PharmGKB", "GENOTYPE", "CARRIER"]
#     columns = ["dbSNP_ID","Gene","Drug(s)","Evidence","Direction of effect"]
#     return report[columns]


# ###
# #Part C: Lauren Jeffery
# #read_clinical_variants
# #split_column
# #strongest_evidence (task 4)
# #parse_alleles (task 5)
# #carrier_status (task 5)
# #please don't ask me to format this further

# def read_clinical_variants(path):
#     """
#     Loading in clinical variants. Takes the path to a tsv file storing clinical data.


#     Returns filtered: dataframe of columns variant (rsid), gene, evidence (level of evidence),
#     and drug. 
#     """
#     try:
#         df = pd.read_csv(
#             path,
#             sep="\t",
#             names = CLINVAR_COLNAMES,
#             header = None
#             )
#     except: 
#         raise ValueError("There was an issue reading the file. Make sure the path is correct and that you have "+
#                          len(CLINVAR_COLNAMES)+" columns in your file.")

#     filtered = df[df["Variant"].str.startswith("rs", na=False)]
#     filtered = split_column(filtered, "Drug")
#     if "rs" not in filtered["Variant"]:
#             raise ValueError("Check to make sure your columns are in order: Variant, Gene, Type, Evidence, Drug, Phenotype.")
#     filtered = filtered[["Variant","Gene","Evidence","Drug"]]
#     return filtered




# def strongest_evidence(map_table, clinical):
#     """
#     Takes mapped file (output of task 2, with cols dbSNP_ID, Gene, Drug(s), Direction of effect, Sentence,
#     ALLELE_PharmGKB, ALLELE_23andme) and merges it with clinical variants w/ cols Variant (rsid only),
#     level of evidence, and drug.

#     Outputs table with only strong evidence sorted by strength of evidence.
#     Sources:
#     https://www.geeksforgeeks.org/pandas/merge-join-two-dataframes-on-multiple-columns-in-pandas/
#     https://www.reddit.com/r/learnpython/comments/1dle3a2/panda_filter_multiple_columns_by_multiple_values/
#     https://www.tutorialspoint.com/article/python-pandas-remove-leading-and-trailing-whitespace-from-more-than-one-column

#     Also used VSCode chat function to troubleshoot this function. Ghost suggestions enabled.
#     """
#     map_table = split_column(map_table, "Drug(s)")
#     map_table["Drug(s)"] = map_table["Drug(s)"].str.strip()
    
#     clinical_kept = clinical[["Variant","Evidence","Drug"]]

#     merged_df = pd.merge(
#         map_table,
#         clinical_kept,
#         left_on=["dbSNP_ID","Drug(s)"],
#         right_on=["Variant","Drug"],
#         how="inner"
#     )
    
#     filtered_merged = merged_df[merged_df["Evidence"].isin(["1A","1B","2A","2B"])]
#     filtered_merged.sort_values("Evidence",ascending=False)
    
#     return filtered_merged
    


# def parse_alleles(input_string):
#     """
#     Split up alleles. I sure hope they're all formatted the same way. 
#     source: https://stackoverflow.com/questions/8270092/remove-all-whitespace-in-a-string

#     Ghost suggestions enabled in VSCode.
#     """
#     acceptable_ouputs = "ACGT "
#     split_string = input_string.upper().strip().replace(" ","")
#     split_string = split_string.split("+")
#     if (~acceptable_ouputs) in split_string:
#         raise ValueError("Bad input to parse_alleles.")
#     return split_string


# def carrier_status(input_statusA, input_statusB):
#     """
#     Again, not super clear on this one based on the assignment, but should
#     make it so the reverse allele (GA rather than AG) is still considered a 
#     carrier. 

#     Carrier status yields a "yes". Non-carrier status yields a "no". 
#     Used VSCode chat function to troubleshoot this function. Ghost suggestions enabled. 
#     """
#     rev_stat_A = input_statusA[::-1]
#     if rev_stat_A in input_statusB:
#         return "yes"

#     else:
#         return "no"

# def read_genotypes(path):
#     """
#     Takes a file with rows rsid and genotype and returns dictionary
#     {rsid: genotype}
#     Sources: https://stackoverflow.com/questions/28679930/how-to-drop-rows-from-pandas-data-frame-that-contains-a-particular-string-in-a-p
#     """
#     try:
#         genotypes_file = pd.read_csv(
#             path, 
#             sep='\t', 
#             names = GENOTYPE_COLNAMES,
#             header=None
#             )
#     except:
#         raise ValueError("There was an issue reading the file.")

#     if "rs" not in genotypes_file["rsid"]:
#         raise ValueError("Check to make sure your columns are in order: Variant/ID, chromosome, position, genotype.")
#     file_no_header = genotypes_file[~genotypes_file["rsid"].str.contains("#")]
#     saved_cols = file_no_header.drop(columns="chromosome").drop(columns="position")
#     genotypes = saved_cols.set_index("rsid").to_dict(orient="index")
#     return genotypes