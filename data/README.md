# Data directory

This directory contains fixtures and the tokenizer vocabulary:

- `test_manifest.tsv`: a small manifest with 20 Khmer words for verification
- `netra/char2idx_cluster.json`: Netra's 2,101-token KCC vocabulary (see
  `netra/README.md` for source and licence)

Put real training data here, or reference it by path in a manifest. The
launcher notebook writes `smoke_manifest.tsv` on demand; it is not checked in.

`vocab.json` is no longer used — configure `tokenizer.char2idx_json` in
`configs/base.yaml` to point at a vocabulary file.
