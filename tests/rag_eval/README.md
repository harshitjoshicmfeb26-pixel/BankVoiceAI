# RAG Gold Evaluation Set (`gold_set.jsonl`) Changelog & Policy

## Split Discipline
- `dev` (`44` cases): Used for retrieval tuning and adding new policy coverage checks.
- `held_out` (`20` cases): Frozen reporting split. Held-out labels are only updated for documented annotation corrections.

## Label Change Log
- **2026-12-22 — `RAG-58` (`"what should I do if I need to change my passwords or PIN"`):**
  Updated `expect_found` from `false` to `true` with `expected_chunk_ids: ["Physical Cards & Credential Safety"]` (`must_contain: ["MPIN"]`). Returning the Physical Cards & Credential Safety chunk (explicitly reminding users not to share passwords, MPIN, or OTP) is a valid, helpful policy response rather than an error.
