import task_helper as th
import variable_helper as vh
import feature_helper as fh
import re
import csv
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

#main()
def main(in_dir="./", out_dir="./"):
    chip = th.read_chip(in_dir+vh.CHIP_FILE, vh.CHIP_COLNAMES, {'ALLELE': 'ALLELE_23andme'})
    pharmgkb = th.read_pharmgkb(in_dir+vh.PHARMGKB_FILE, {'Alleles': 'ALLELE_PharmGKB'})
    vars_split_pharmgkb = th.split_column(pharmgkb, 'Variant/Haplotypes')
    merged = th.merge_chip_pharmgkb(chip, vars_split_pharmgkb, "dbSNP_ID", "Variant/Haplotypes", vh.MERGED_COLNAMES)

    #task 2: drug efficacy
    eff = th.filter_associations(merged)
    eff_filt = eff[["dbSNP_ID","Gene","Drug(s)","Direction of effect","Sentence","ALLELE_PharmGKB","ALLELE_23andme"]]
    eff_filt.to_csv(out_dir+'23andme_PharmGKB_map.tsv', sep='\t', index=False)

    #task 3: what the chip misses
    pgx_eff = pd.read_csv(in_dir+vh.PHARMGKB_FILE, sep='\t', quoting=csv.QUOTE_NONE)
    cov = th.coverage_per_gene(pgx_eff, chip)
    cov.to_csv(out_dir+'23andme_PharmGKB_coverage.tsv', sep='\t', index=False)
    th.plot_coverage(cov, 'project1_coverage.png')

    #part 4: strongest evidence
    clinvar = th.read_clinical_variants(in_dir+vh.CLINVAR_FILE)
    strong_ev = th.strongest_evidence(eff, clinvar)
    strong_ev.to_csv(out_dir+'23andme_PharmGKB_evidence.tsv', sep='\t', index=False)

    #part 5: A person's reportc
    genotypes = th.read_genotypes(vh.GENOTYPES_FILE)
    report = th.person_report(strong_ev,genotypes,th.parse_alleles,th.carrier_status)
    report.to_csv(out_dir+'23andme_PharmGKB_report.tsv', sep='\t', index=False)

    print("ran")



####FEATURES MAIN

# def run_LJ_feature(in_dir="./", out_dir="./"):
#     CLINVAR_COLNAMES = ["Variant","Gene","Type","Evidence","Drug","Phenotype"]
#     clinvar_file = in_dir+vh.CLINVAR_FILE
    
#     pharm = th.read_pharmgkb(in_dir+vh.PHARMGKB_FILE)
#     chip = th.read_chip(in_dir+vh.CHIP_FILE)
#     merged=th.merge_chip_pharmgkb(chip,pharm)
#     mapped=th.filter_associations(merged)
#     mapped_clinical= fh.get_clinvar_effect(mapped_file=mapped,clinvar_file_path=clinvar_file)
#     pct_decreased,pct_toxic,pct_effic = fh.make_percent_dicts(mapped_clinical)
#     type_effect_table,proportion=fh.make_assoc_table(pct_decreased,pct_toxic,pct_effic)
#     print(proportion)
#     type_effect_table.to_csv(out_dir+"/Decreased_genes_assoc_toxicity.csv",sep='\t', index=False)

def run_LJ_feature(in_dir="./", out_dir="./"):
    pharm = th.read_pharmgkb(vh.PHARMGKB_FILE, {'Alleles': 'ALLELE_PharmGKB'})
    chip = th.read_chip(vh.CHIP_FILE, vh.CHIP_COLNAMES, {'ALLELE': 'ALLELE_23andme'})
    merged=th.merge_chip_pharmgkb(chip,pharm, "dbSNP_ID", "Variant/Haplotypes", vh.MERGED_COLNAMES)
    mapped=th.filter_associations(merged)
    mapped_clinical= fh.get_clinvar_effect(mapped_file=mapped,clinvar_file_path="data/clinicalVariants.tsv")
    pct_decreased,pct_toxic,pct_effic = fh.make_percent_dicts(mapped_clinical)
    type_effect_table,proportion=fh.make_assoc_table(pct_decreased,pct_toxic,pct_effic)
    print(proportion)
    type_effect_table.to_csv(out_dir+"Decreased_genes_assoc_toxicity.csv",sep='\t', index=False)
    print("ran")


def run_SA_feature(in_dir, out_dir):
    """Run Sally's feature: estimate, print and save the carrier fraction and the histogram.

    Steps:
      1. read the frequencies
      2. estimate the carrier fraction (200 x 1,000 people) and print it
      3. save the result to level1A_carrier_fraction.tsv
      4. simulate once more, count the alleles per person, save the histogram
    Author: Sally Alma'ani
    """
    frequencies = fh.read_allele_frequencies(in_dir + vh.ALLELE_FREQUENCY_FILE)
    result = fh.estimate_carrier_fraction(frequencies, th.carrier_status)
    print("level-1A carriers:", {key: round(value, 3) for key, value in result.items()})
    pd.DataFrame([result]).to_csv(out_dir + "level1A_carrier_fraction.tsv", sep="\t", index=False)
    counts = fh.count_alt_alleles(fh.simulate_genotypes(frequencies), frequencies)
    fh.plot_simulation(counts, out_dir + "level1A_alleles_per_person.png")
    print("ran")

def run_DS_feature(in_dir="./", out_dir="./"): 
    """Run Davis' feature: Verify that the sentence column in evidence matches 
    the annotated direction and allele.
    
    Steps:
        1. Generate the evidence file
        2. Parse the sentence column of the evidence file for allele and direction
        3. verify that parsing the sentence column matches the allele and direction 
            columns
        4. save mismatched rows to file
    Author: Davis Sineath
    """
    chip_file = in_dir+vh.CHIP_FILE
    pharmgkb_file = in_dir+vh.PHARMGKB_FILE
    chip = th.read_chip(in_dir+vh.CHIP_FILE, vh.CHIP_COLNAMES, {'ALLELE': 'ALLELE_23andme'})
    pharmgkb = th.read_pharmgkb(in_dir+vh.PHARMGKB_FILE, {'Alleles': 'ALLELE_PharmGKB'})
    vars_split_pharmgkb = th.split_column(pharmgkb, 'Variant/Haplotypes')
    merged = th.merge_chip_pharmgkb(chip, vars_split_pharmgkb, "dbSNP_ID", "Variant/Haplotypes", vh.MERGED_COLNAMES)
    eff = th.filter_associations(merged)
    clinvar = th.read_clinical_variants(in_dir+vh.CLINVAR_FILE)
    strong_ev = th.strongest_evidence(eff, clinvar)
    strong_ev.to_csv(out_dir+'23andme_PharmGKB_evidence.tsv', sep='\t', index=False)
    mismatched_rows = fh.compare_sentence_consensus(strong_ev, 'Sentence')
    mismatched_rows.to_csv(out_dir+'23andme_PharmGKB_evidence_sentence_disagreement.tsv', sep='\t', index=False)


if __name__ == "__main__":
    main()
    run_LJ_feature()
    run_SA_feature("data/", "")
    run_DS_feature()
