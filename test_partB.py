"""Hand-worked tests for Sally Alma'ani's functions (part B and the level-1A feature).

Run:  python -m pytest test_partB.py -v
Author: Sally Alma'ani
"""

import pandas as pd
import pytest

from Team7_Project1 import (carriers_1a, coverage_per_gene, estimate_carrier_fraction,
                            filter_associations, person_report, read_allele_frequencies,
                            simulate_genotypes)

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


def parse_alleles(text):
    """Stand-in for the team's parse_alleles, only for these tests."""
    return [part.strip() for part in text.split("+")]


def carrier_status(genotype, alleles):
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
    kept = filter_associations(TOY)
    assert kept["Variant/Haplotypes"].tolist() == ["rs1", "rs2", "rs3", "CYP2D6*4"]
    assert len(TOY) == 7, "the input must not change"


def test_filter_other_category():
    assert filter_associations(TOY, "toxicity")["Variant/Haplotypes"].tolist() == ["rs5"]


# --- coverage_per_gene ----------------------------------------------------------
def test_coverage_counts_each_rsid_once():
    # G1: rs1 (twice, counted once), rs2, rs3 -> 3 rsIDs, rs1 and rs3 on the chip
    # G2: rs9 -> 1, not on the chip, CYP2D6*4 and the SLC6A4 name are not rsIDs
    cov = coverage_per_gene(PGX, CHIP)
    assert list(cov["GENE_SYMBOL"]) == ["G1", "G2"]
    assert list(cov["RSIDS_PHARMGKB"]) == [3, 1]
    assert list(cov["RSIDS_ON_CHIP"]) == [2, 0]
    assert list(cov["FRACTION_ON_CHIP"]) == [0.667, 0.0]


def test_coverage_after_split_column():
    pgx_lists = PGX.copy()
    pgx_lists["Variant/Haplotypes"] = pgx_lists["Variant/Haplotypes"].str.split(",")
    cov = coverage_per_gene(pgx_lists, CHIP)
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
    report = person_report(evidence, genotypes, parse_alleles, carrier_status)
    assert report["Genotype"].tolist() == ["GA", "CC", "AG", "--"]
    assert report["Carrier"].tolist() == ["yes", "no", "unknown", "no call"]


# --- feature: level-1A carriers -------------------------------------------------
def test_hand_worked_example_two_rsids():
    # 1 - (1 - 0.5)^2 * (1 - 0.5)^2 = 1 - 0.0625 = 0.9375
    two = pd.concat([frequency_table(0.5), frequency_table(0.5).assign(dbSNP_ID="rs2")])
    result = estimate_carrier_fraction(two, carrier_status, n_people=2000, n_repeats=20)
    assert result["expected"] == pytest.approx(0.9375)
    assert result["mean"] == pytest.approx(0.9375, abs=0.02)


def test_frequency_zero_gives_no_carriers():
    freq = frequency_table(0.0)
    assert not carriers_1a(simulate_genotypes(freq, 500), freq, carrier_status).any()


def test_frequency_one_gives_everyone_tt():
    freq = frequency_table(1.0)
    simulated = simulate_genotypes(freq, 500)
    assert set(simulated["rs1"]) == {"TT"}
    assert carriers_1a(simulated, freq, carrier_status).all()


def test_mean_alt_copies_close_to_2p():
    copies = simulate_genotypes(frequency_table(0.3), 20000)["rs1"].str.count("T")
    assert copies.mean() == pytest.approx(0.6, abs=0.03)


def test_same_seed_same_result():
    freq = frequency_table(0.4)
    assert simulate_genotypes(freq, 100, seed=1).equals(simulate_genotypes(freq, 100, seed=1))


def test_bad_frequency_raises(tmp_path):
    path = tmp_path / "frequencies.tsv"
    frequency_table(1.5).to_csv(path, sep="\t", index=False)
    with pytest.raises(ValueError):
        read_allele_frequencies(path)
