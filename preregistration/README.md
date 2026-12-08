# Preregistration documents

The documents are copies of the versions at the last registration commit in the author's research repository, identical except that the names of the individual reviewers and assistants recorded in them were replaced by role labels (designer, implementer, reviewer); no design, rule, or threshold was changed
(a local git repository; the hashes below are those commits). The settings files they cite are in `../configs/`.
Paths inside the documents (`docs/design/...`, `configs/...`, `src/...`, `results/...`) refer to the research repository; the
documents here are the ones in `docs/design/`. Internal references (other design documents, claim-ledger IDs) are left as written.

| Document | First commit | Last commit (version copied) | Experiment started |
|---|---|---|---|
| `e1_realdata_bsens_prereg_20261207.md` (E1, and its section 10: C_A) | `fe121d5` 2026-12-07 18:42:48 +0900 | `a97c582` 2026-12-07 19:59:31 +0900 | E1 main 2026-12-07 19:21:48 (after `5fe9922`, 19:21:34); C_A 20:29 |
| `e2_rho_sweep_mcmc_prereg_20261207.md` (E2) | `fe121d5` 2026-12-07 18:42:48 +0900 | `a97c582` 2026-12-07 19:59:31 +0900 | 2026-12-07 19:59:48 |
| `e2_ladder_prereg_20261208.md` (E2L, v1.2) | `4e83e98` 2026-12-08 16:26:36 +0900 | `54d90d0` 2026-12-08 (v1.2, before results) | run started after `54d90d0` |
| `../configs/e1_e2_prereg_20261207.yaml` | `fe121d5` | `e6a842a` 2026-12-07 19:16:21 +0900 | |
| `../configs/e1_e2_ca_addendum_20261207.yaml` | `a97c582` | `a97c582` | |

Intermediate commits of E1/E2: `e6a842a` (2026-12-07 19:16:21, v2/v3 before results) and `5fe9922` (19:21:34, the right end of the `b` grid stated before results).
The commit `a97c582` added the secondary arm C_A to both documents while E1 main was running (E1 main finished at 20:28). Its commit message states that C_A was
added before the results and does not change the main judgements, families or stopping cells; see the change log inside each document.

Full commit hashes: `fe121d5b502fd86e5b80eba1c5ef56cf2c4f3ab7`, `e6a842ae580284393ebb91fe53b53ec497bbc2d0`, `a97c5824eb8bd0b20d5fc52f8e151b3c2a14dad8`,
`4e83e98fe89ac8a4d37e3fdbcbcd8458c97c58e4`, `dc36228fd22d9148aedf3277747f3e6331a2b658`, `54d90d085ff040c3c51f5c8f657e170dc4b599b9`.
