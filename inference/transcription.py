"""Local TrOCR transcription for the existing PenGPT photo workflow."""

import numpy as np
import torch
import torch.nn.functional as F


MODEL_NAME = "microsoft/trocr-base-handwritten"


class Transcriber:
    """Return ``(text, legibility)`` pairs for handwritten image crops.

    The interface matches the old photo-workflow transcriber. The model is
    loaded from the local Hugging Face cache only. TrOCR runs before InkSight,
    so it can use CUDA without competing with InkSight's generation batches.
    """

    def __init__(self, model=MODEL_NAME, batch_size=8, max_new_tokens=32):
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        self.batch_size = batch_size
        self.max_new_tokens = max_new_tokens
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            self.processor = TrOCRProcessor.from_pretrained(
                model, local_files_only=True, use_fast=False
            )
            self.model = VisionEncoderDecoderModel.from_pretrained(
                model, local_files_only=True
            ).to(self.device).eval()
            if self.device.type == "cuda":
                self.model.half()
        except OSError as exc:
            raise RuntimeError(
                f"TrOCR model {model!r} is not available in the local cache; "
                "download/cache it separately before running this local workflow."
            ) from exc

    def _read_batch(self, images):
        inputs = self.processor(
            images=[image.convert("RGB") for image in images],
            return_tensors="pt",
        )
        with torch.inference_mode():
            generated = self.model.generate(
                inputs.pixel_values.to(
                    device=self.device, dtype=next(self.model.parameters()).dtype
                ),
                max_new_tokens=self.max_new_tokens,
                num_beams=1,
                return_dict_in_generate=True,
                output_scores=True,
            )

        texts = self.processor.batch_decode(
            generated.sequences, skip_special_tokens=True
        )
        pad = self.model.generation_config.pad_token_id
        eos = self.model.generation_config.eos_token_id
        eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
        rows = []
        for row, text in enumerate(texts):
            entropies = []
            for step, scores in enumerate(generated.scores):
                pos = step + 1  # sequences begin with the decoder start token
                if pos >= generated.sequences.shape[1]:
                    break
                token = int(generated.sequences[row, pos])
                if token in eos_ids or token == pad:
                    break
                log_probs = F.log_softmax(scores[row].float(), dim=-1)
                entropies.append(float(-(log_probs.exp() * log_probs).sum()))

            # Keep the existing 1–10 gate, using normalized token-distribution
            # certainty as a local proxy for the old visual legibility rating.
            vocab_size = generated.scores[0].shape[-1] if generated.scores else 1
            certainty = (
                1 - np.mean(entropies) / np.log(vocab_size)
                if entropies and vocab_size > 1 else 0.0
            )
            legibility = int(np.clip(np.rint(10 * certainty), 0, 10))
            rows.append((text.strip(), legibility))
        return rows

    def __call__(self, images):
        results = []
        for start in range(0, len(images), self.batch_size):
            results.extend(
                self._read_batch(images[start:start + self.batch_size])
            )
        return results
