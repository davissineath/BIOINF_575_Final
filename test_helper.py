import re
import csv
import os
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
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
TEST_CHIP_FILE = (
    "chr1\t69869\trs548049170\tT\n"
    "chr1\t74792\trs13328684\tG\n")

TEST_PHARMGKB_FILE = (
    "Variant Annotation ID\tVariant/Haplotypes\tGene\tDrug(s)\tPMID\t"
    "Phenotype Category\tSignificance\tNotes\tSentence\tAlleles\t"
    "Specialty Population\tMetabolizer types\tisPlural\t"
    "Is/Is Not associated\tDirection of effect\tPD/PK terms\t"
    "Multiple drugs And/or\tPopulation types\t"
    "Population Phenotypes or diseases\t"
    "Multiple phenotypes or diseases And/or\t"
    "Comparison Allele(s) or Genotype(s)\t"
    "Comparison Metabolizer types\n"

    "1451834452\tCYP3A4*1, CYP3A4*17\tCYP3A4\tnifedipine\t15634941\t"
    "Other, Metabolism/PK\tnot stated\tin vitro expression\t"
    "CYP3A4 *17 is associated with decreased\t*17\t\t\tIs\t"
    "Associated with\tdecreased\tmetabolism of\t\t\t\t\t*1\t\n"

    "1453073660\trs548049170\tDPP4\tsitagliptin\t39792745\t"
    "Efficacy\tyes\tPatients with the rs2909451\t"
    "Genotype TT is associated with decreased\tTT\t\t\tIs\t"
    "Associated with\tdecreased\tresponse to\t\t"
    "in people with\tOther:Diabetes Mellitus, Type 2\t\t\t\n")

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

def test_read_chip(tmp_path):
    """
    Test that the chip file loads as expected using handwritten example.
 
    Author: Davis Sineath
    """
    file_path = tmp_path / "test_data.tsv"
    file_path.write_text(TEST_CHIP_FILE)

    expected = pd.DataFrame({
        "CHR": ["chr1", "chr1"],
        "POS": [69869, 74792], 
        "dbSNP_ID": ["rs548049170", "rs13328684"], 
        "ALLELE_23andme": ["T", "G"]
    })

    result = th.read_chip(file_path, vh.CHIP_COLNAMES, {'ALLELE': 'ALLELE_23andme'})

    pd.testing.assert_frame_equal(result, expected)

def test_read_pharmgkb(tmp_path):
    """
    Test that the var_drug_ann.tsv table loads as expected with the correct
    columns and missing values using handwritten example.

    Author: Davis Sineath
    """
    file_path = tmp_path / "test_variants.tsv"

    # Handwritten example file matches expected df
    file_path.write_text(TEST_PHARMGKB_FILE)

    expected = pd.DataFrame({
        "Variant Annotation ID": [1451834452, 1453073660],
        "Variant/Haplotypes": ["CYP3A4*1, CYP3A4*17", "rs548049170"],
        "Gene": ["CYP3A4", "DPP4"],
        "Drug(s)": ["nifedipine", "sitagliptin"],
        "PMID": [15634941, 39792745],
        "Phenotype Category": ["Other, Metabolism/PK", "Efficacy"],
        "Significance": ["not stated", "yes"],
        "Notes": [
            "in vitro expression",
            "Patients with the rs2909451"
        ],
        "Sentence": [
            "CYP3A4 *17 is associated with decreased",
            "Genotype TT is associated with decreased"
        ],
        "ALLELE_PharmGKB": ["*17", "TT"],
        "Specialty Population": np.nan,
        "Metabolizer types": np.nan,
        "isPlural": ["Is", "Is"],
        "Is/Is Not associated": ["Associated with", "Associated with"],
        "Direction of effect": ["decreased", "decreased"],
        "PD/PK terms": ["metabolism of", "response to"],
        "Multiple drugs And/or": np.nan,
                
        "Population types": [float("nan"), "in people with"],
        "Population Phenotypes or diseases": [
            float("nan"), 
            "Other:Diabetes Mellitus, Type 2"
        ],
        "Multiple phenotypes or diseases And/or": np.nan,
        "Comparison Allele(s) or Genotype(s)": ["*1", float("nan")],
        "Comparison Metabolizer types": np.nan
    })

    # Run your data loading function
    result = th.read_pharmgkb(file_path, {'Alleles': 'ALLELE_PharmGKB'})

    # Validate the output
    pd.testing.assert_frame_equal(result, expected)

def test_split_column():
    """
    Verify that comma-separated variants are split into
    individual rows using handwritten example.

    Author: Davis Sineath
    """
    df = pd.DataFrame({
        "Variant/Haplotypes": ["rs2909451,rs2909452", "rs2909453"],
        "Gene": ["CYP3A4", "DPP4"],
        "Drug(s)": ["ibupropfen", "metformin"]
    })

    expected = pd.DataFrame({
        "Variant/Haplotypes": ["rs2909451", "rs2909452", "rs2909453"],
        "Gene": ["CYP3A4", "CYP3A4", "DPP4"],
        "Drug(s)": ["ibupropfen", "ibupropfen", "metformin"]
    }, index=[0, 0, 1])

    result = th.split_column(df, "Variant/Haplotypes")

    pd.testing.assert_frame_equal(result, expected)


def test_merge_chip_pharmgkb(tmp_path):
    """
    Test that the merge correctly uses the dbSNP_ID and only
    includes matching rows. 

    Author: Davis Sineath
    """
    file_path = tmp_path / "test_chip.tsv"
    file_path.write_text(TEST_CHIP_FILE)
    chip = th.read_chip(file_path, vh.CHIP_COLNAMES, {'ALLELE': 'ALLELE_23andme'})

    file_path = tmp_path / "test_variants.tsv"
    file_path.write_text(TEST_PHARMGKB_FILE)
    pharmgkb = th.read_pharmgkb(file_path, {'Alleles': 'ALLELE_PharmGKB'})
    merged = th.merge_chip_pharmgkb(chip, pharmgkb, "dbSNP_ID", "Variant/Haplotypes", vh.MERGED_COLNAMES)

    expected = pd.DataFrame({
            "dbSNP_ID": ["rs548049170"],
            "Gene": ["DPP4"],
            "Drug(s)": ["sitagliptin"],
            "PMID": [39792745],
            "Phenotype Category": ["Efficacy"],
            "Significance": ["yes"],
            "Is/Is Not associated": ["Associated with"],
            "Direction of effect": ["decreased"],
            "Notes": ["Patients with the rs2909451"],
            "Sentence": ["Genotype TT is associated with decreased"],
            "ALLELE_PharmGKB": ["TT"],
            "ALLELE_23andme": ["T"]
        })
    
    pd.testing.assert_frame_equal(merged, expected)

def test_mismatched_alleles():
    """
    Test if the parsing feature captures when there is a mismatch in sentece and 
    annotated allele.

    Author: Davis Sineath
    """
    # Create annotated example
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
    mismatched_rows = fh.compare_sentence_consensus(test_evidence, 'Sentence')

    assert len(mismatched_rows) == 1
    assert mismatched_rows["parsed allele"].iloc[0] == "G"
    assert mismatched_rows["ALLELE_PharmGKB"].iloc[0] == "TT"

def test_mismatched_directions():
    """
    Test if the parsing feature captures when there is a mismatch in sentence
    and annotated direction of effect.

    Author: Davis Sineath
    """
    # Create handwritten example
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
    mismatched_rows = fh.compare_sentence_consensus(test_evidence, 'Sentence')

    assert len(mismatched_rows) == 1
    assert mismatched_rows["parsed direction"].iloc[0] == "decreased"
    assert mismatched_rows["Direction of effect"].iloc[0] == "increased"

# ============ Tests: Sally Alma'ani (task 2, 3, 5 and the level-1A feature)
# Author: Sally Alma'ani

# --- toy data, worked by hand -------------------------------------------------
TOY = pd.DataFrame({
    "Variant/Haplotypes": ["rs1", "rs2", "rs3", "rs4", "rs5", "CYP2D6*4", "rs6"],
    "Gene":               ["G1",  "G1",  "G1",  "G2",  "G2",  "CYP2D6",   "G3"],
    "Phenotype Category": ["Efficacy", "efficacy", "Dosage, Efficacy",
                           "Efficacy", "Toxicity", "Efficacy", "Efficacy"],
    "Significance":       ["yes", "YES", "yes", "no", "yes", "yes", "yes"],
    "Is/Is Not associated": ["Associated with"] * 6 + ["Not associated with"],
})

PGX = pd.DataFrame({
    "Variant/Haplotypes": ["rs1", "rs1", "rs2, rs3", "rs9", "CYP2D6*4", "SLC6A4 L allele-rs25531C"],
    "Gene":               ["G1",  "G1",  "G1",       "G2",  "CYP2D6",   "SLC6A4"],
})
CHIP = pd.DataFrame({"dbSNP_ID": ["rs1", "rs3", "i7000", "rs100"]})


def _toy_parse_alleles(text):
    """Stand-in for the team's parse_alleles, only for these tests."""
    return [part.strip() for part in text.split("+")]


def _toy_carrier_status(genotype, alleles):
    """Stand-in for the team's carrier_status (genotype as a list of letters)."""
    genotype = "".join(genotype)
    if genotype in ("--", ""):
        return "no call"
    if any(not set(allele) <= set("ACGT") for allele in alleles):
        return "unknown"
    for allele in alleles:
        if (len(allele) == 1 and allele in genotype) or sorted(allele) == sorted(genotype):
            return "yes"
    return "no"


def frequency_table(p):
    """One rsID with ALT frequency p."""
    return pd.DataFrame({"dbSNP_ID": ["rs1"], "GENE_SYMBOL": ["G"], "REF": ["C"],
                         "ALT": ["T"], "ALT_FREQUENCY": [p]})


# --- filter_associations --------------------------------------------------------
def test_filter_keeps_significant_efficacy_rows():
    # rs4: significance no; rs5: toxicity; rs6: "Not associated with"
    kept = th.filter_associations(TOY)
    assert kept["Variant/Haplotypes"].tolist() == ["rs1", "rs2", "rs3", "CYP2D6*4"]
    assert len(TOY) == 7, "the input must not change"


def test_filter_other_category():
    assert th.filter_associations(TOY, "toxicity")["Variant/Haplotypes"].tolist() == ["rs5"]


# --- coverage_per_gene ----------------------------------------------------------
def test_coverage_counts_each_rsid_once():
    # G1: rs1 (twice, counted once), rs2, rs3 -> 3 rsIDs, rs1 and rs3 on the chip
    # G2: rs9 -> 1, not on the chip, CYP2D6*4 and the SLC6A4 name are not rsIDs
    cov = th.coverage_per_gene(PGX, CHIP)
    assert list(cov["GENE_SYMBOL"]) == ["G1", "G2"]
    assert list(cov["RSIDS_PHARMGKB"]) == [3, 1]
    assert list(cov["RSIDS_ON_CHIP"]) == [2, 0]
    assert list(cov["FRACTION_ON_CHIP"]) == [0.667, 0.0]


def test_coverage_after_split_column():
    pgx_lists = PGX.copy()
    pgx_lists["Variant/Haplotypes"] = pgx_lists["Variant/Haplotypes"].str.split(",")
    cov = th.coverage_per_gene(pgx_lists, CHIP)
    assert list(cov["RSIDS_PHARMGKB"]) == [3, 1]
    assert list(cov["RSIDS_ON_CHIP"]) == [2, 0]


# --- person_report --------------------------------------------------------------
def test_person_report_adds_genotype_and_carrier():
    evidence = pd.DataFrame({
        "dbSNP_ID": ["rs4244285", "rs10", "rs11", "rs12"],
        "Gene": ["CYP2C19", "X", "Y", "Z"],
        "Drug(s)": ["clopidogrel", "a", "b", "c"],
        "Evidence": ["1A", "1B", "2A", "2B"],
        "Direction of effect": ["decreased", "increased", "increased", "decreased"],
        "ALLELE_PharmGKB": ["AA + AG", "T", "*4", "CC"],
    })
    genotypes = {"rs4244285": "GA", "rs10": "CC", "rs11": "AG"}
    report = th.person_report(evidence, genotypes, _toy_parse_alleles, _toy_carrier_status)
    assert report["Genotype"].tolist() == ["GA", "CC", "AG", "--"]
    assert report["Carrier"].tolist() == ["yes", "no", "unknown", "no call"]


# --- feature: level-1A carriers -------------------------------------------------
def test_hand_worked_example_two_rsids():
    # 1 - (1 - 0.5)^2 * (1 - 0.5)^2 = 1 - 0.0625 = 0.9375
    two = pd.concat([frequency_table(0.5), frequency_table(0.5).assign(dbSNP_ID="rs2")])
    result = fh.estimate_carrier_fraction(two, _toy_carrier_status, n_people=2000, n_repeats=20)
    assert result["expected"] == pytest.approx(0.9375)
    assert result["mean"] == pytest.approx(0.9375, abs=0.02)


def test_frequency_zero_gives_no_carriers():
    freq = frequency_table(0.0)
    assert not fh.carriers_1a(fh.simulate_genotypes(freq, 500), freq, _toy_carrier_status).any()


def test_frequency_one_gives_everyone_tt():
    freq = frequency_table(1.0)
    simulated = fh.simulate_genotypes(freq, 500)
    assert set(simulated["rs1"]) == {"TT"}
    assert fh.carriers_1a(simulated, freq, _toy_carrier_status).all()


def test_mean_alt_copies_close_to_2p():
    copies = fh.simulate_genotypes(frequency_table(0.3), 20000)["rs1"].str.count("T")
    assert copies.mean() == pytest.approx(0.6, abs=0.03)


def test_same_seed_same_result():
    freq = frequency_table(0.4)
    assert fh.simulate_genotypes(freq, 100, seed=1).equals(fh.simulate_genotypes(freq, 100, seed=1))


def test_bad_frequency_raises(tmp_path):
    path = tmp_path / "frequencies.tsv"
    frequency_table(1.5).to_csv(path, sep="\t", index=False)
    with pytest.raises(ValueError):
        fh.read_allele_frequencies(path)
