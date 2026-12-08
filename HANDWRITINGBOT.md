# HandwritingBot project direction

HandwritingBot is a local-only handwriting generation project built on PenGPT. Its goal is to produce real pen-stroke trajectories in a personalized style, then render them as SVG/PDF and eventually export plotter coordinates.

## Planned pipeline

1. Render handwriting PDFs into page images locally and retain page and region coordinates.
2. Detect candidate lines and words with image segmentation. TrOCR can recognize text in a crop, but `microsoft/trocr-base-handwritten` is a recognizer, not a word-box detector. A detector/segmenter must propose regions first.
3. Pair each handwritten crop with the correct text. Prefer source text extracted from the original PDF or supplied by the user. Treat TrOCR output as a suggestion and review uncertain words.
4. Run InkSight on each image crop with its verified text, reconstruct stroke paths, and retain its quality checks and diagnostics.
5. Normalize accepted paths into PenGPT's expected coordinate, baseline, scale, and pen-up/pen-down representation.
6. Fit and save a local PenGPT style vector from verified text/stroke pairs. Keep the pretrained `hand.npz` unchanged.
7. Generate words in that style, lay them out as documents, and export stroke-based SVG/PDF. Build an API/MCP layer only after this path is reliable.

## Dataset quality rules

- Keep original PDFs and derived personal handwriting data local and out of Git by default.
- Preserve source PDF, page number, region box, image crop, text, transcription provenance, InkSight result, quality decision, and normalization metadata for each sample.
- Never silently accept a model transcription as ground truth. Flag uncertain or mismatched samples for correction.
- Do not train on multiword crops labeled as one word, clipped words, underlines, diagrams, or low-quality reconstructed strokes.
- Keep a held-out subset of pages or words to compare generated handwriting against samples that were not used to fit the style.

## What a useful PDF batch needs

Handwriting PDFs are enough to propose regions and build image crops. Reliable labels also need either embedded/source text, a matching typed transcription, or human correction of OCR suggestions. With those labels, the pipeline can create a traceable dataset and reject bad crops rather than passing every OCR result into style fitting.

## Current repository facts

- The PenGPT base model loads locally from `hand.npz`; it is ignored by Git and must remain unchanged.
- InkSight weights and tokenizer are local under `inksight/` and ignored by Git.
- The existing `fit_style()` fits a numeric writer vector; it does not require adding a writer identity to the pretrained writer list.
- The current personal samples and experiments are exploratory. The old photo workflow's automatic word crops and InkSight reconstruction did not produce enough clean samples, so that path needs controlled diagnosis before it is used for dataset creation.
- No API, MCP server, cloud inference, or plotter control is part of the first working milestone.
