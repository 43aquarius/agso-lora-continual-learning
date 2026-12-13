# Log Archive & Security Audit (Phase 2.6)

All 4 previously untracked Kaggle `.log` files (ignored by `.gitignore` pattern `*.log`) were audited for secrets (API keys, tokens, passwords) and verified against their respective `SHA256SUMS.txt` manifests before force-staging via `git add -f` (without modifying `.gitignore` or duplicating `SHA256SUMS.txt` entries).

| Log Path | Size (Bytes) | SHA-256 | In `SHA256SUMS.txt` | Secret Scan |
|---|---:|---|---|---|
| `data/phase24_mechanism_validation/agso-lora-phase-2-4-mechanism-validation.log` | 11688 | `b01233c152252e7b390054dff83ed5569e53aee1baf9452282f61ca25a4eea15` | Yes (exact match) | 0 hits (PASS) |
| `data/phase24_banchor_3seed_results/agso-lora-phase-2-4-b-anchor-3-seed-s42.log` | 11908 | `cb4007ad2a3f952d3f34177cdc3947030a7da94ea53bd2547ad1b3155c11d5e5` | Yes (exact match) | 0 hits (PASS) |
| `data/phase24_banchor_3seed_results/agso-lora-phase-2-4-b-anchor-3-seed-s1024.log` | 11977 | `edb14814e357cd51439c7c5c401419437fb2dfb30829e2597a2c51551cd5132b` | Yes (exact match) | 0 hits (PASS) |
| `data/phase24_banchor_3seed_results/agso-lora-phase-2-4-b-anchor-3-seed-s2026.log` | 11707 | `2468d0e563a2a15a70442956387acee29f001d87b8008b2cf8c3c0f8cf91d98a` | Yes (exact match) | 0 hits (PASS) |
