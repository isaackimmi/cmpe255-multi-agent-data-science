---
name: income-loading
description: Acquire UCI Adult and establish the development split for income prediction.
---

Verify UCI source and file hashes. Keep adult.test sealed until approval. Parse the 15 fields of adult.data, normalize whitespace and unknown values, reject unexpected labels. Split 80/20 stratified with seed 42. Check row identity disjointness and class proportions. Report duplicate patterns separately from row identity. Pass training only to exploration.
