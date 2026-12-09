import task_helper as th
import variable_helper as vh
import feature_helper as fh
import re
import csv
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

#main()
def main(in_dir, out_dir):
    #assigning colnames for each data file type used in this function.
    CHIP_COLNAMES = []
    PGX_COLNAMES = []
    CLINVAR_COLNAMES = ["Variant","Gene","Type","Evidence","Drug","Phenotype"]
    GENOTYPE_COLNAMES = ["rsid","chromosome","position","genotype"]
    #files as variables
    chip_file = in_dir+vh.CHIP_FILE
    pharmgkb_file = in_dir+vh.PHARMGKB_FILE
    clinvar_file = in_dir+vh.CLINVAR_FILE
    genotypes_file = in_dir+vh.GENOTYPES_FILE
    #task 1: on the chip
    chip = th.read_chip(chip_file)
    pharmgkb = th.read_pharmgkb(pharmgkb_file)
    vars_split_pharmgkb = th.split_column(pharmgkb, 'Variant/Haplotypes')
    merged = th.merge_chip_pharmgkb(chip, vars_split_pharmgkb)
    #task 2: drug efficacy
    eff = th.filter_associations(merged)
    eff_filt = eff[["dbSNP_ID","Gene","Drug(s)","Direction of effect","Sentence","ALLELE_PharmGKB","ALLELE_23andme"]]
    eff_filt.to_csv(out_dir+'23andme_PharmGKB_map.tsv', sep='\t', index=False)
    #task 3: what the chip misses
    pgx_eff = pd.read_csv(pharmgkb_file, sep='\t', quoting=csv.QUOTE_NONE)
    cov = th.coverage_per_gene(pgx_eff, chip)
    cov.to_csv(out_dir+'23andme_PharmGKB_coverage.tsv', sep='\t', index=False)
    th.plot_coverage(cov, 'project1_coverage.png')
    #part 4: strongest evidence
    clinvar = th.read_clinical_variants(clinvar_file)
    strong_ev = th.strongest_evidence(eff, clinvar)
    strong_ev.to_csv(out_dir+'23andme_PharmGKB_evidence.tsv', sep='\t', index=False)
    #part 5: A person's report
    genotypes = th.read_genotypes(genotypes_file)
    report = th.person_report(strong_ev,genotypes,parse_alleles,carrier_status)
    report.to_csv(out_dir+'23andme_PharmGKB_report.tsv', sep='\t', index=False)
    print("ran")



####FEATURES MAIN

def run_LJ_feature(in_dir, out_dir):
    CLINVAR_COLNAMES = ["Variant","Gene","Type","Evidence","Drug","Phenotype"]
    clinvar_file = in_dir+vh.CLINVAR_FILE
    
    pharm = th.read_pharmgkb(in_dir+vh.PHARMGKB_FILE)
    chip = th.read_chip(in_dir+vh.CHIP_FILE)
    merged=th.merge_chip_pharmgkb(chip,pharm)
    mapped=th.filter_associations(merged)
    mapped_clinical= fh.get_clinvar_effect(mapped_file=mapped,clinvar_file_path=clinvar_file)
    pct_decreased,pct_toxic,pct_effic = fh.make_percent_dicts(mapped_clinical)
    type_effect_table,proportion=fh.make_assoc_table(pct_decreased,pct_toxic,pct_effic)
    print(proportion)
    type_effect_table.to_csv(out_dir+"/Decreased_genes_assoc_toxicity.csv",sep='\t', index=False)



if __name__ == "__main__":
    main()
    run_LJ_feature()
