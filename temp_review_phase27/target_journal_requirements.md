# Target Journal Requirements Checklist: Knowledge and Information Systems (KAIS)

- **Verified Date**: 2026-12-13
- **Official Sources Checked**:
  - KAIS Author FAQ: `https://kais.zhonghuapu.com/FAQ.shtml`
  - KAIS Accepted Paper Preparation: `https://kais.zhonghuapu.com/accepted.shtml`
  - Springer Nature LaTeX Author Support (`sn-jnl.cls`): `https://www.springernature.com/gp/authors/campaigns/latex-author-support`
  - Springer Nature Editorial & AI Policies: `https://www.springernature.com/gp/policies/editorial-policies`

## 1. Initial Submission vs. Post-Acceptance Typesetting (Strictly Separated)
- **Initial Review Submission**:
  - **Template**: `sn-jnl.cls` is **NOT mandatory** for initial peer review. KAIS FAQ explicitly states that any common LaTeX style file is acceptable if the journal style file is not used, and Springer typesets accepted papers into the journal format. Accordingly, we **retain the clean, compilable `article` format** for initial submission.
  - **References (Initial)**: Standard consistent numbered bracket citations (`[1]`) are acceptable for initial review.
- **Post-Acceptance Final Preparation (Only Upon Acceptance)**:
  - **Template**: Springer Nature `sn-jnl.cls` (or `kais.cls` / Springer production conversion).
  - **References (Final)**: KAIS accepted-paper guide specifies author-year `(Author Year)` with first three authors + `et al.` (whereas Springer Nature `sn-jnl` defaults to `sn-basic.bst` numbered/name-date depending on journal option).
  - **Technical Biographies**: Required only for accepted regular papers (`<=150` words per author + passport-size photo).

## 2. Manuscript Elements & Policy Checklist
- **Abstract**: 150–250 words (KAIS accepted guide notes `<=200` words; current abstract is concise and free of undefined abbreviations/citations).
- **Keywords**: 4–6 keywords (4–8 in KAIS accepted guide) — 5 keywords included.
- **Peer Review**: Single-anonymous (single-blind); confirm real author names, affiliations, and emails before portal upload.
- **Declarations**: Funding, Competing Interests, Data & Code Availability, and AI-Assistance Disclosure included as `[To Be Confirmed]` placeholders.
- **Springer Nature AI Policy**: LLMs cannot be listed as authors; substantive AI assistance in writing/code/analysis must be transparently disclosed, and generative AI images are prohibited (all 3 figures are programmatic `matplotlib` plots from raw CSVs).

## 3. Scope-Fit Risk Assessment (Objective Note)
- **Risk**: KAIS emphasizes knowledge systems and advanced information systems. Because this manuscript focuses on LLM continual-learning optimization (`B-anchor`) and standard NLP/reasoning benchmarks rather than an end-to-end deployed knowledge/information system, it carries **moderate venue-scope risk** compared to core ML/NLP venues (e.g., ICLR, NeurIPS, ACL, EMNLP). No unverified domain applications are added to artificially inflate scope fit.
