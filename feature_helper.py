from task_helper import split_column
import variable_helper as vh
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re
import csv

###LJ Feature:
def get_clinvar_effect(mapped_file, clinvar_file_path):
    """
    Take mapped file with columns dbSNP_ID, Gene, Drug(s), Direction of effect, Sentence, ALLELE_PharmGKB, ALLELE_23and me
    and a clinvar file with columns Variant, Gene, Type, Drug, Phenotype, Evidence and merge into a table with columns:
        rsID,
        Gene,
        Direction of effect,
        Type

    Author: Lauren Jeffery
    """
    #re-reading clinvar file because read_clinical_variants drops the Type col, 
    #which I need.
    try:
        clinvar_file = pd.read_csv(
            clinvar_file_path,
            sep="\t",
            names=vh.CLINVAR_COLNAMES,
            header=None
        )
    except FileNotFoundError:
        raise FileNotFoundError("Clinical variant file does not exist.")

    if len(clinvar_file.columns) != len(vh.CLINVAR_COLNAMES):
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
    
    Author: Lauren Jeffery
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

    Author: Lauren Jeffery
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


#FEATURE - Sally Alma'ani
# Question: how many people carry at least one allele whose drug-response association has
# level 1A evidence (the strongest PharmGKB level, the one clinical guidelines act on)?
#
# Motivation: pharmacogenomic testing changes prescribing only if actionable alleles are
# common. Task 5 looked at one person, but here we ask how often a random person would have a
# level-1A result. If most people carry at least one, testing before prescribing would
# matter for most patients. Researchers can use the estimate to argue for
# pre-emptive panel testing, and the per-variant frequencies show which genes a panel
# must cover.
#
# Data: data/allele_frequencies.tsv (9 rows, tab-separated, read with pandas.read_csv).
# One row per level-1A rsID found in the person's report (task 4/5), with columns
# dbSNP_ID, GENE_SYMBOL, REF, ALT, ALT_FREQUENCY (the global frequency of the effect
# allele), ACTIONABLE (yes / no) and SOURCE. Frequencies come from dbSNP ALFA
# (https://www.ncbi.nlm.nih.gov/snp/docs/gsr/alfa/) and gnomAD
# (https://gnomad.broadinstitute.org/), one from PMC7170817 (rs2231142, European).
# rs1801159 and rs1801265 (DPYD) are marked ACTIONABLE = no: CPIC states they have no
# clinically relevant effect, so they are left out of the main estimate.
#
# Hand-worked example (it is the first test): one rsID with ALT frequency p = 0.5.
# Under Hardy-Weinberg a person is not a carrier with probability (1 - p)^2 = 0.25,
# so the expected carrier fraction is 1 - 0.25 = 0.75. With two rsIDs of p = 0.5 each,
# 1 - 0.25 * 0.25 = 0.9375.
#
# Pseudocode of the feature:
#   1. read the allele frequency of each level-1A rsID (skip the non-actionable ones)
#   2. repeat 200 times:
#        a. simulate 1,000 people: for each rsID, draw 0, 1 or 2 ALT copies (binomial(2, p))
#        b. for each person and rsID, ask carrier_status if the genotype carries the ALT allele
#        c. a person is a carrier if any rsID says "yes"; record the fraction of carriers
#   3. report the mean and the 95 % interval of the 200 fractions
#   4. compare with the exact value 1 - product of (1 - p)^2 over the rsIDs
#   5. plot how many level-1A alleles each simulated person carries

def read_allele_frequencies(path, frequency_col="ALT_FREQUENCY", actionable_only=True):
    """Read the allele frequency table of the level-1A rsIDs.

    In:  path            the .tsv file (see Data above)
         frequency_col   the column with the effect-allele frequency
         actionable_only keep only the rows with ACTIONABLE == "yes"
    Out: a DataFrame, one row per rsID (dbSNP_ID, GENE_SYMBOL, REF, ALT, ALT_FREQUENCY, ...)
    Steps:
      1. read the file with pandas
      2. raise ValueError if a frequency is missing or outside 0-1
      3. keep the actionable rows 
    Author: Sally Alma'ani
    """
    table = pd.read_csv(path, sep="\t")
    bad = ~table[frequency_col].between(0, 1)
    if bad.any():
        raise ValueError(f"frequencies outside 0-1: {list(table.loc[bad, 'dbSNP_ID'])}")
    if actionable_only and "ACTIONABLE" in table.columns:
        table = table[table["ACTIONABLE"] == "yes"]
    return table.reset_index(drop=True)


def simulate_genotypes(frequencies, n_people=1000, seed=575):
    """Simulate the genotypes of n_people at each rsID (Hardy-Weinberg).

    In:  frequencies  the table of read_allele_frequencies (dbSNP_ID, REF, ALT, ALT_FREQUENCY)
         n_people     the number of simulated people
         seed         the seed of the random generator (same seed -> same result)
    Out: a DataFrame, one row per person, one column per rsID, genotype strings ("CC", "CT", "TT")
    Steps:
      1. for each rsID, draw the number of ALT copies of every person: binomial(2, p)
      2. turn 0 / 1 / 2 copies into "REF REF", "REF ALT", "ALT ALT"
    Author: Sally Alma'ani
    """
    rng = np.random.default_rng(seed)
    genotypes = {}
    for rsid, ref, alt, p in zip(frequencies["dbSNP_ID"], frequencies["REF"],
                                 frequencies["ALT"], frequencies["ALT_FREQUENCY"]):
        alt_copies = rng.binomial(2, p, size=n_people)
        genotypes[rsid] = [ref * (2 - copies) + alt * copies for copies in alt_copies]
    return pd.DataFrame(genotypes)


def carriers_1a(simulated, frequencies, carrier_function):
    """Is each simulated person a carrier of at least one level-1A ALT allele?

    In:  simulated         the table of simulate_genotypes
         frequencies       the table of read_allele_frequencies
         carrier_function  the task 5 carrier_status: carrier_function(list(genotype), [alt])
    Out: a Series of True / False, one per person
    Steps:
      1. for each rsID, apply carrier_function to every person's genotype
      2. a person is a carrier if any rsID gives "yes"
    Author: Sally Alma'ani
    """
    carries = pd.DataFrame({
        rsid: simulated[rsid].map(lambda genotype, a=alt: carrier_function(list(genotype), [a]) == "yes")
        for rsid, alt in zip(frequencies["dbSNP_ID"], frequencies["ALT"])
    })
    return carries.any(axis=1)


def count_alt_alleles(simulated, frequencies):
    """Number of level-1A ALT copies per person, summed over the rsIDs.

    In:  the tables of simulate_genotypes and read_allele_frequencies
    Out: a Series of integers, one per person (the input of plot_simulation)
    Steps:
      1. for each rsID, count the ALT letters in every person's genotype (0, 1 or 2)
      2. add the counts over the rsIDs
    Author: Sally Alma'ani
    """
    return sum(simulated[rsid].str.count(alt)
               for rsid, alt in zip(frequencies["dbSNP_ID"], frequencies["ALT"]))


def estimate_carrier_fraction(frequencies, carrier_function, n_people=1000,
                              n_repeats=200, seed=575):
    """The fraction of carriers: its mean and 95 % interval over repeated simulations.

    In:  frequencies, carrier_function  as in carriers_1a
         n_people   people per simulation;  n_repeats  number of simulations
    Out: a dictionary {"mean", "low", "high", "expected"} - "expected" is the exact
         Hardy-Weinberg value 1 - product of (1 - p)^2, to check the simulation against
    Steps:
      1. repeat n_repeats times: simulate n_people, take the fraction of carriers
      2. mean and 2.5 / 97.5 percentiles of the fractions
      3. the expected value from the formula
    Author: Sally Alma'ani
    """
    fractions = [
        carriers_1a(simulate_genotypes(frequencies, n_people, seed + i),
                    frequencies, carrier_function).mean()
        for i in range(n_repeats)
    ]
    expected = 1 - np.prod((1 - frequencies["ALT_FREQUENCY"]) ** 2)
    return {"mean": float(np.mean(fractions)),
            "low": float(np.percentile(fractions, 2.5)),
            "high": float(np.percentile(fractions, 97.5)),
            "expected": float(expected)}


def plot_simulation(counts, path, title="Level-1A alleles per simulated person"):
    """Histogram of the number of level-1A ALT alleles per person; saves it to path.

    In:  counts  the Series of count_alt_alleles;  path  the .png file;  title  the title
    Out: the figure (also saved to path)
    Steps:
      1. one bar per number of alleles (0, 1, 2, ...)
      2. label the axes and the title, save the figure to path
    Author: Sally Alma'ani
    """
    fig, ax = plt.subplots(figsize=(6, 3.6))
    bins = np.arange(counts.max() + 2) - 0.5
    ax.hist(counts, bins=bins, color="#2a78d6", edgecolor="white")
    ax.set_xlabel("level-1A variant alleles per person")
    ax.set_ylabel(f"people (of {len(counts):,})")
    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return fig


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