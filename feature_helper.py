from task_helper import split_column
import variable_helper as vh
import pandas as pd

###LJ Feature:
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
