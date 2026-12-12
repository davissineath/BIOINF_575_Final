import re
import csv
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import variable_helper as vh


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
    """Return the first of `names` that is a column of `table`.

    Author: Sally Alma'ani
    """
    for name in names:
        if name in table.columns:
            return name
    raise KeyError(f"none of the columns {names} is in the table")


def _clean_text(series):
    """Lower case, no surrounding spaces, missing values as ''.

    Author: Sally Alma'ani
    """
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
    Author: Sally Alma'ani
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
    Author: Sally Alma'ani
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
    Loading in clinical variants. Takes the path to a tsv file storing clinical data with
    columns variant, gene, type, level of evidence, phenotype
    
    Returns filtered: dataframe of columns variant (rsid), gene, evidence (level of evidence),
    and drug. 
    
    Author: Lauren Jeffery
    """
    try:
        df = pd.read_csv(
            path,
            sep="\t",
            header = None
            )
    except FileNotFoundError:
        raise FileNotFoundError("File does not exist.")
    
    if len(df.columns) != len(vh.CLINVAR_COLNAMES):
        raise ValueError("File has the wrong number of columns.")

    df.columns = vh.CLINVAR_COLNAMES #naming columns once # has been confirmed.

    filtered = df[df["Variant"].str.startswith("rs", na=False)] #filtering non-rsid values.
    filtered = split_column(filtered, "Drug")
    filtered = filtered[["Variant","Gene","Evidence","Drug"]] #selecting cols to keep
    return filtered

def carrier_status(input_statusA, input_statusB):
    """
    Makes it so the reverse allele (GA rather than AG) is still considered a 
    carrier. Also indicate whether genotypes match. 

    Takes a string or a list in input_statusA and input_statusB. Returns a string.
    Carrier status yields a "yes". Non-carrier status yields a "no". 
    missing genotype or -- yields "no call"
    unknown = ALLELE_PharmGKB doesn't work.

    Example: carrier_status("TC",["CT"]) > yes
             carrier_status("AA","4*") > unknown

    Used VSCode chat function to troubleshoot this function. Ghost suggestions enabled. 
    Author: Lauren Jeffery
    Edits: Davis Sineath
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
    Takes a genotype file with columns rsid, chromosome, position, and genotype and returns dictionary
    {rsid: genotype}.
    Removes header indicated by character #.
    Sources: https://stackoverflow.com/questions/28679930/how-to-drop-rows-from-pandas-data-frame-that-contains-a-particular-string-in-a-p
    https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.to_dict.html
    https://pandas.pydata.org/docs/reference/api/pandas.read_csv.html
    Author: Lauren Jeffery
    """
    try:
        genotypes_file = pd.read_csv(
            path, 
            sep='\t', 
            comment="#", 
            dtype=str
            )
    except FileNotFoundError:
        raise FileNotFoundError("File does not exist.")

    if len(genotypes_file.columns) != len(vh.GENOTYPE_COLNAMES):
        raise ValueError("File does not have the right number of columns.")

    genotypes_file.columns = vh.GENOTYPE_COLNAMES #name here once # of columns has been confirmed.
    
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
    Author: Lauren Jeffery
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
    Author: Sally Alma'ani
    """
    variant_col = _find_column(pgx_efficacy, "Variant/Haplotypes", "dbSNP_ID")
    gene_col = _find_column(pgx_efficacy, "Gene", "GENE_SYMBOL")

    variants = _one_variant_per_row(pgx_efficacy[[gene_col, variant_col]], variant_col)
    variants[gene_col] = variants[gene_col].fillna("").astype(str).str.strip()

    is_rsid = variants[variant_col].str.match(vh.RSID_PATTERN)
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
    Author: Sally Alma'ani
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
    Takes a string indicating genotype and reports a list with the genotype. If the genotype is
    listed as two, separated by a +, it will return both.
    Example:
    parse_alleles("AA + CC") > ["AA","CC"]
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
    Author: Sally Alma'ani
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