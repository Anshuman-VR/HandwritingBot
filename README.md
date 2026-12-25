# HandwritingBot

![One phrase in 21 hands the model never trained on, and twelve drawings](static/hero.png)

*Left: one phrase in the hands of 21 writers held out of training; the model read one to three real words by each and continued in
their hand. Right: drawings from typed prompts, the best third of the samples of each, chosen by eye; the bottom eight combine things
in ways that appear in none of the labels or captions it was trained on.*

This is a transformer trained to generate pen strokes. It emits pen strokes one token at a time, the way a language model emits words, and
the same code trained on different data gives two models. The handwriting model (6M parameters, a 6 MB file) writes any text in
any of 1,192 hands, print or cursive, holds a hand steady over a page, and can pick up a new hand from a photo of a few words. The
drawing model (54M parameters, a 50 MB file) draws what a phrase describes, including things and scenes it was never shown, in the
manner of several kinds of drawing. Both run from one numpy file on a laptop, and the weights of both are open: they download
from this repository's release the first time they are asked for.

The paper is in [`paper/`](paper/). It asks where the performance comes from, with an ablation of each part of the recipe: data,
augmentation and training on several words by one writer at a time matter most, while pen-position features, BPE merges and, for
handwriting, model size matter little.


<img src="static/out_write.svg" width="300">



![two photos of handwriting, the words found in each, the model's copy of them, and new text in each hand](static/photo_hands.png)

*What `hand.py` makes of two photos: part of the photo, some of the words it found there, the model's copy of them, and new text in
that hand. Left: a letter by the poet Sara Teasdale (`static/sample.jpg`; public domain, Missouri Historical Society). Right:
a paragraph one person printed on a NIST handwriting sample form in 1989 (`static/sample_print.jpg`; public domain, NIST Special
Database 19), tinted the colour of the letter's paper here so that it reads as a scan. `static/sample_hand.png` and `static/sample_print_hand.png` are the two figures as `hand.py` saves them, and
`tools/photo_hands.py` sets them side by side.*

```bash
pip install torch transformers                                       # only to turn typed words into what the model is told
python inference/pen.py draw "a rabbit|a castle" --n 4 --seed 2       # 3. drawings -> sketch.svg, three seconds each
```

<img src="static/out_draw.svg" width="300">

## Interpretability

What the two models learned, drawn by `python -m tools.interp` (`--only` picks which figures) from the trained checkpoints, `hand.pt`
and `sketch.pt` in the release (`pip install -e ".[interp]"` adds what it imports). The figures that score held-out examples also need
the data, which is not released.

**Where the pen goes next.** After each stroke of a cat, the chance that the next stroke inks each spot, from 128 sampled
continuations. Early on the next stroke could be the back, a leg or the face; later the choices narrow. The boxes below lay every
possible next token where it would land, weighted by its probability.

![where the next stroke of a drawing goes](static/next.png)

Handwriting is far more certain: the next 24 tokens follow nearly one path, the letters still to come.

![where the pen goes next in handwriting](static/next_hand.png)

**Reading the letters.** The cross-attention heads of the handwriting model divide the text among themselves by position. One head
in layer 4 puts 81% of its attention on the letter being written, others read the next letter or both, and the rest read a wide
window. Silencing the head that reads the current letter costs more than silencing any other. A crossed t is read twice, once for
its stem and again for its cross. This figure is the paper's, drawn by `paper/figures/heads_plot.py`.

![what each cross-attention head reads, what silencing it costs, and five heads followed over two words](static/heads.png)

**Which heads matter.** Silencing one attention head at a time shows a handful carry most of the loss: in handwriting one
cross-attention head and two first-layer self-attention heads, in drawings two first-layer self-attention heads. Most of the rest
cost under 0.02 nats each.

![what silencing each attention head costs](static/knockout.png)

**How writers relate.** Every writer's learned vector, placed by UMAP and written as that writer's "hello": print on the left,
cursive on the right, the hands from archives along the bottom. Colour is where a writer's pages came from.

![every writer's hello](static/writers.png)

**How drawings relate.** Held-out drawings shown to the model with no prompt, placed by its own activations. They sort by source,
which is to say by how they are drawn; with each source's average taken away they sort by what they show.

![drawings by activation](static/drawings.png)

## Setup and training

**Writing** needs numpy alone: `pen.py` is one file that imports nothing else here. `python inference/pen.py write --writers` lists
the hands. In Python, `Pen("hand.npz").write(text, writer)` returns each word's points.

**Drawing** is numpy too. The words go through the text half of SigLIP 2 in `inference/words.py`, which is what needs torch, and a
375 MB download beside the model's 50 MB. `Pen("sketch.npz").draw("a cat")` returns a drawing's points; `--guidance`, `--ink` and
`--strokes` push a drawing towards its words, or ask for more or less of it.

**A hand from a photo.** `hand.py` proposes word crops, reads them with the locally cached TrOCR model, and independently asks
InkSight to read and reconstruct strokes for each crop. The existing comparison and quality checks select usable stroke candidates,
then the frozen  model fits one style vector. TrOCR loads with `local_files_only=True`; no transcription API or network call is
used. InkSight weights and tokenizer must also be present locally under `inksight/`.

For a folder of handwriting PDFs, run the same crop, transcription, InkSight comparison, and quality path over each page:

```powershell
python tools/process_handwriting_pdfs.py dataset --out dataset/processed
```

The run saves OCR suggestions for review, accepted crops and stroke arrays, a local style profile, and an SVG preview under a
timestamped output directory. It checkpoints completed pages and can resume without repeating TrOCR:

```powershell
python tools/process_handwriting_pdfs.py dataset --resume-candidates dataset/processed/<run>/ocr_review.jsonl
```

The `ocr_legibility_proxy` field estimates recognizer certainty and should not be treated as a human legibility rating. Review OCR
text before treating the resulting samples as ground-truth training labels.



Each run writes `best.pt`, `last.pt`, `metrics.jsonl` and progress sheets to `out/<name>/`. Every evaluation logs training loss,
held-out loss, `word score` (nats per base pen move on each held-out example alone, which does not depend on the tokenizer, so it
is the number to compare runs by) and `text rank` (each of 16 examples scored under its own prompt and the other 15; 1 is perfect).
The released models score 0.711 (handwriting) and 0.588 (drawings), on the held-out examples their checkpoints were chosen by.
`--preset` names a recipe directly: `cursive`, `mix`, `quickdraw`, `sketch`, and the two controls of the ablations, `graves` (a
Graves-style LSTM) and `polar` (the Cursive Transformer's tokenizer).

`tools/train_cloud.sh` runs a plan (`tools/plan.txt`: a name and arguments a line) on a spot 8xA100 node of your Google Cloud
project (`PROJECT=...`) and pulls the results; `tools/gcp.sh` finds, watches and deletes the node.

## Data

The two models were trained on 495,590 handwritten words and 477,670 drawings. The datasets are not released; the paper's appendix
describes how they were built, and its data table names every source.

**Handwriting** is 1,255 writers from seven sources: two collections gathered for research (CSAFE and the CEDAR letter), letters and
diaries from the Internet Archive and the Library of Congress, study notes from public GitHub repositories, and the trackpad words
of the Cursive Transformer. Most of it began as scanned pages. Pages were cut into words, the words were read and traced back into
pen strokes, and what came out was checked and filtered hard: between a third and a half of the words survive. The model only ever
sees strokes, set on a common baseline at a common size.

**Drawings** come from ten sources, the largest being Quick, Draw!, Sketchy and TU-Berlin. Each source was scored for quality, and
of the 50 million drawings in Quick, Draw! the best 0.5% are kept. Every drawing was described in words in up to 17 ways. The model
is told a vector of one of those descriptions, or of the drawing itself.

To train on your own, a dataset is a Parquet file in one layout, read by `strokes.py`: one drawing or word a row, a `label`, and
five list columns for the strokes.

```python
from strokes import save_strokes
save_strokes([{"id": "me/0", "label": "hello", "writer": "me", "strokes": [[[0.0, 0.0], [0.01, -0.02]]]}], "data/mine.hand.parquet", unit=2e-3)
```

Handwriting has y pointing down, the baseline at y = 0, an x-height of 0.123 and points about 0.01 apart;
`python pengpt.py check --dataset data/mine.hand.parquet` checks a file and training refuses one that is off. A drawing is scaled so
its longer side is 1. Several files are pooled with `--dataset "a.hand.parquet:3,b.hand.parquet"`, where `:3` makes each of a
file's rows three times as likely.

## How it works

![strokes, a walk on a grid, BPE merges, augmentation, words in one hand, and the decoder](static/overview.png)

**Tokens.** Pen points are snapped to a grid and motion becomes a walk on it: eight compass directions plus `DOWN` and `UP`. BPE
merges common runs into single tokens, so one token is a short stroke. Handwriting learns 512 merges on a 0.02 grid; drawings share
1,024 merges on a grid of 80 cells (`data/sketch_tokens.json`). Read back, a stroke is drawn as the
curve its walk stands for: the corners of the walk, found within half a grid step, shape a smooth curve that keeps sharp turns and
the stroke's ends and number of points. The numpy pen, the training code and the browser all do this as they decode.

![roundtrip](static/roundtrip.png)

**Model.** A nanochat-style decoder: rotary positions, RMSNorm, QK-norm, ReLU² MLPs, no biases, a logit soft cap, and
cross-attention over what the model is told. Block matrices train with Muon and everything else with AdamW. It is told where its pen
is as sines and cosines of the pen's offset added to each token and, for drawings, as a rotary encoding in self-attention, so
strokes drawn near each other attend to each other.

**What it is told.** A short context beside the strokes. For handwriting it is the bytes of the text; for drawings it is a SigLIP 2
vector of the drawing's picture, label or caption, so at sampling a typed sentence stands in for any of them. Either way the context
starts with one learned vector for the source: the writer, or the dataset a drawing came from. Drawings are sometimes trained with
nothing told, which is what guidance at sampling pushes against.

**Long text** is written two words per call, each call continuing from the last word written, so the hand stays steady:

![iliad](static/iliad.png)

## Packing a model

```bash
python -m tools.pack --checkpoint out/mix8/best.pt --out hand.npz --bits 8  # 8 bits a weight: 5.8 MB
```

`tools/pack.py` gives each matrix 3 to 8 bits: it takes gradients of the loss on held-out data, weighs how far rounding moves each
weight by its squared gradient, and lowers the bits of whichever matrix costs least until the average is `--bits`. The released
models are packed at 8: the handwriting model is 5.8 MB and loses 0.001 nats a token; the drawing model is 50 MB and loses 0.003. At
the default of 7 they are 4.4 MB and 44 MB and lose 0.002 and 0.004. `pen.py` imports
nothing from the rest of the repository, so a packed model keeps working as the training code changes.


