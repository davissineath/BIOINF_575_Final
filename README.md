# Team 7 Final Project BIOINF 575
Authors: Sally Alma'ani, Lauren Jeffery, and Davis Sineath

## Usage: 
Run the project using ```python run_project.py``` to run main along with both functions.

Use the test functions with ```pytest test_helper.py```. 

## File Descriptions: 
- task_helper.py contains the functions used to complete the assignment tasks
- feature_helper.py contains the functions used to complete individual features
- test_helper.py contains pytest functions used to test all functions
- variable_helper.py contains the global varibles used throughout the project
- environment.yml contains the conda environment requirements
- data/ contains the data given for the assignment
- Team_contributions_template.txt contains the answers to team and individual questions
- data/allele_frequencies.tsv contains allele frequencies for Sally's feature

## Function breakdown:
1. Load  
   read_chip(path) -> chip table, rsIDs only                                   A  
   read_pharmgkb(path) -> annotation table, columns renamed, every line kept   A    
   read_clinical_variants(path) -> rsID, gene, level, one drug per row         C  
   read_genotypes(path) -> {rsID: genotype}                                    A  
2. Analysis  
   split_column(table, column) -> one row per value of "warfarin, acenocoumarol" C  
   merge_chip_pharmgkb(chip, pgx) -> merged table (task 1)                     A  
   filter_associations(table, category="efficacy") -> tasks 2 and 3            B  
   coverage_per_gene(pgx_efficacy, chip) -> coverage table (task 3)            B  
   strongest_evidence(map_table, clinical) -> evidence table (task 4)          C  
   parse_alleles("AA + AG") -> ["AA", "AG"]                                    C  
   carrier_status("GA", ["AG"]) -> "yes"                                       C  
   person_report(evidence, genotypes) -> report table (task 5)                 B  
3. Plots  
   plot_coverage(coverage, path) -> the bar plot (task 3)                      B  
5. Main  
   main(data_dir, out_dir) -> runs everything, saves the files                 C  
4. Features
  4. Features
   Sally Alma'ani - How many people carry a level-1A drug-response allele?
   read_allele_frequencies(path) -> level-1A allele frequencies
   simulate_genotypes(frequencies) -> simulated genotypes
   carriers_1a(simulated, frequencies, carrier_function) -> carrier yes/no per person
   count_alt_alleles(simulated, frequencies) -> alleles per person
   estimate_carrier_fraction(frequencies, carrier_function) -> carrier fraction + 95% interval
   plot_simulation(counts, path) -> histogram
   
   
   Feature: Lauren Jeffery
   How many genes are associated with both decreased efficacy and toxicity? What about efficacy?
   get_clinvar_effect(mapped_table, clinvar_path) -> mapped_clinvar file with cols [dbSNP_ID, Gene, Drug(s), Direction of
   effect, type]
   make_percent_dicts(mapped_clinvar) -> for each gene, dictionaries of percentages of reports of decreased efficacy,
   toxicity, efficacy
   make_assoc_table (pct_decreased_dict, pct_toxicity_dict, pct_efficacy_dict) -> Decreased_gene_association.tsv showing
   genes + % reports of decreased effect (>50% filter) + % reports of toxicity + % reports of efficacy + whether associated
   with toxicity or efficacy or tied + printed report of % of genes associated with each category

   Feature: Davis Sineath
   Do the direction and genotype columns match what is in the sentence field?
   parse_sentence(sentence) -> extracts genotype or allele from a sentence
   compare_sentence_consensus(evidence, sentence_col, allele_col) -> columns of evidence table + additional columns for 
   entries where parsed information does not match listed direction of effect.
   
