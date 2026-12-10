import re
import csv
import os
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import task_helper as th
import feature_helper as fh
import variable_helper as vh
from Team7_Project1 import compare_sentence_consensus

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
                                     "Gene" : ["geneA","geneA","geneA","geneB","geneC"],
                                     "Drug(s)" : ["drugA","drugB","drugC","drugD","drugE"],
                                     "Direction of effect" : ["decreased","increased","decreased","decreased","increased"],
                                     "Type" : ["Toxicity","Efficacy","Toxicity","Efficacy","Efficacy"]
                                     })

COLS_FOR_STRONGEST_EV = ["dbSNP_ID", "GENE_SYMBOL", 
                         "DRUG_NAME", "LEVEL", 
                         "DIRECTION", "ALLELE_PharmGKB", 
                         "SENTENCE"]

tmp_path = os.getcwd()+"/tmp/"
tmp_dir = os.makedirs(tmp_path, exist_ok=True)

def write_clinvar_file(tmp_path, lines):
    """Write a small clinical variation file and return it's path.
    Code by C. Mitrea, taken and modified from BIOINF575 homework
    assignment 5.
    """
    path = tmp_path / "clinvar.tsv"
    tmp_file = open(path,"w")
    header = "variant\tgene\ttype\tlevel of evidence\tchemicals\tphenotypes\n"
    tmp_file.write(header + "\n".join(lines) + "\n")
    tmp_file.close()
    return path

def write_genotype_file(tmp_path, lines):
    path = tmp_path / "test_genotype.tsv"
    tmp_file = open(path,"w")
    header = "#####comment\n#rsid\tchromosome\tposition\tgenotype\n"
    tmp_file.write(header + "\n".join(lines) + "\n")
    tmp_file.close()
    return path

def write_map_file(tmp_path, lines):
    path = tmp_path / "test_mapped.tsv"
    tmp_file = open(path,"w")
    header = "dbSNP_ID\tGene\tDrug(s)\tDirection of effect\tSentence\tALLELE_PharmGKB\tALLELE_23andme\n"
    tmp_file.write(header + "\n".join(lines) + "\n")
    tmp_file.close()
    return path

def test_parse_alleles():
    test_allele = "AA + GG"
    test_output = th.parse_alleles(test_allele)
    assert test_output == ["AA","GG"]

def test_parse_alleles_accepts_case_mismatch():
    test_allele = "AA + ag"
    test_output = th.parse_alleles(test_allele)
    assert test_output == ["AA","AG"]

def test_strongest_ev_loads_cols():
    test_strongest_ev = th.strongest_evidence(TEST_MAPPED_FILE,TEST_CLINVAR_FILE)
    assert len(test_strongest_ev.columns) == len(COLS_FOR_STRONGEST_EV)

def test_strongest_ev_order():
    test_strongest_ev = th.strongest_evidence(TEST_MAPPED_FILE,TEST_CLINVAR_FILE)
    assert test_strongest_ev["Evidence"].iloc[1] == "1A"

def test_carrier_status_works():
    test_result = th.carrier_status(["GA"],["AG"])
    assert test_result == "yes"

def test_carrier_status_identifies_failure():
    test_result = th.carrier_status(["GA"],["--"])
    assert test_result == "no call"

def test_read_clinvar_loads_cols(tmp_path):
    small_clinvar = write_clinvar_file(tmp_path, ["rstestvariant_A\ttestgene_A\tToxicity\t1A\ttestdrug_A\tneoplasms"])
    small_read = th.read_clinical_variants(small_clinvar)
    assert len(small_read.columns) == 4

def test_read_clinvar_one_drug_per_line(tmp_path):
    small_clinvar = write_clinvar_file(tmp_path, ["rstestvariant_A\ttestgene_A\tToxicity\t1A\ttestdrug_A\tneoplasms"])
    small_read = th.read_clinical_variants(small_clinvar)
    assert "," not in small_read["Drug"]

def test_read_genotypes_returns_dict(tmp_path):
    small_genotype = write_genotype_file(tmp_path, ["rsid1\tX\t10000\tAA"])
    small_read = th.read_genotypes(small_genotype)
    assert type(small_read) == dict

def test_read_genotypes_removes_header(tmp_path):
    small_genotype = write_genotype_file(tmp_path, ["rsid1\tX\t10000\tAA"])
    small_read = th.read_genotypes(small_genotype)
    assert "#" not in small_read

def test_get_clinvar_effect_loads_cols(tmp_path):
    small_file = write_clinvar_file(tmp_path, ["rstestvariant_A\ttestgene_A\tToxicity\t1A\ttestdrug_A\tneoplasms"])
    test_merge = fh.get_clinvar_effect(TEST_MAPPED_FILE,tmp_path / "clinvar.tsv")
    assert len(test_merge.columns) == 5

def test_get_clinvar_splits_cols(tmp_path):
    small_file = write_clinvar_file(tmp_path, ["rstestvariant_A\ttestgene_A\tToxicity\t1A\ttestdrug_A,testdrug_B\tneoplasms"])
    test_merge = fh.get_clinvar_effect(TEST_MAPPED_FILE,tmp_path / "clinvar.tsv")
    assert "," not in test_merge["Drug(s)"]

def test_percent_dicts_counts_right():
    test_dict_decreased, test_dict_toxic, test_dict_effic = fh.make_percent_dicts(TEST_MERGED_MAP_CLINVAR)
    assert test_dict_decreased["geneA"] == 66.67

def test_percent_dicts_only_takes_decreased():
    test_dict_decreased, test_dict_toxic, test_dict_effic = fh.make_percent_dicts(TEST_MERGED_MAP_CLINVAR)
    assert "geneC" not in test_dict_decreased.keys()

def test_make_assoc_table_loads_cols():
    test_decrease_dict = {"geneA":100.0, "geneB":60.0, "geneC":40.0, "geneD":70.0}
    test_toxicity_dict = {"geneA":50.0, "geneB":100.0, "geneC":0.0, "geneD":70.0}
    test_efficacy_dict = {"geneA":50.0, "geneB":100.0, "geneC":60.0, "geneD":10.0}
    test_assoc_table,prop = fh.make_assoc_table(test_decrease_dict,test_toxicity_dict,test_efficacy_dict)
    assert len(test_assoc_table.columns) == 4

def test_make_assoc_table_counts_ties():
    test_decrease_dict = {"geneA":100.0, "geneB":60.0, "geneC":40.0, "geneD":70.0}
    test_toxicity_dict = {"geneA":50.0, "geneB":100.0, "geneC":0.0, "geneD":70.0}
    test_efficacy_dict = {"geneA":50.0, "geneB":100.0, "geneC":60.0, "geneD":10.0}
    test_assoc_table,prop = fh.make_assoc_table(test_decrease_dict,test_toxicity_dict,test_efficacy_dict)
    assert "Tied" in test_assoc_table["association"].values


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

