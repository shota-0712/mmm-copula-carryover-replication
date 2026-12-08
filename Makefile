# Replication targets. Interpreters: PY_MMM (requirements-mmm.txt) and PY_LIGHT (requirements-light.txt); JOBS=4 by default.
# Example: make all PY_MMM=.venv_mmm/bin/python PY_LIGHT=.venv_light/bin/python
export PY_MMM PY_LIGHT JOBS
.PHONY: all data test kflogcg e1 e1ca e2 e2l numbers figures wordcount

all: data test e1 e1ca e2 e2l numbers figures wordcount

data:            ## download raw data, rebuild book_mmm_input.csv, stage intermediates (checksums)
	bash scripts/01_download_data.sh
	bash scripts/02_build_data.sh
test:            ## fast checks, no production MCMC
	bash scripts/00_tests.sh
kflogcg:         ## production kflogcg fit (65 brands), needed by e1ca
	bash scripts/03_fit_kflogcg.sh
e1:              ## E1 main (445 fits)
	bash scripts/04_e1.sh
e1ca: kflogcg e1 ## E1 secondary arm C_A (65 fits)
	bash scripts/05_e1_ca.sh
e2:              ## E2 (4,400 fits)
	bash scripts/06_e2.sh
e2l: e2          ## E2L ladder (reuses E2)
	bash scripts/07_e2l.sh
numbers:         ## paper/numbers.tex and Figure 2 (needs e1, e1ca, e2)
	bash scripts/08_numbers_figures.sh
figures: numbers ## Figure 1 and Figure 2
wordcount:
	bash scripts/09_wordcount.sh
