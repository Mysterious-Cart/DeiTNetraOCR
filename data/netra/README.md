# Netra cluster vocabulary

`char2idx_cluster.json` is vendored verbatim from Netra OCR:

- Source: https://huggingface.co/Netra-Lab/Netra-OCR/resolve/main/pytorch/char2idx_cluster.json
- Size: 43,726 bytes
- Entries: 2,101 (1,922 multi-codepoint Khmer Character Cluster tokens)
- Specials: `<pad>` 0, `<unk>` 1, `<sos>` 2, `<eos>` 3, `<mask>` 2100

Do not edit or reorder entries. The token ids must match the warm-started Netra
decoder; changing them invalidates every checkpoint seeded from
`khmerocr_cluster_ar.pth`.

## Licence and attribution

Netra OCR's repository code is MIT-licensed. The Hugging Face model card for
`Netra-Lab/Netra-OCR` marks the published weights `license: other` (mixed), and
the recognition weights were trained partly on `KhmerSynthetic1M`
(research-only). Check the model card before commercial use or redistribution.

Tokenizer logic ported into `src/deitnetra/text/` is a clean adaptation of the
MIT-licensed Netra training code (KCC segmentation and decode cleanup).
