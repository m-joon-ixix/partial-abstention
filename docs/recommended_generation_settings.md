# Recommended generation settings

This note documents the model-author/reference sampling condition stored in
`configs/inference_recommended_*.json`. These are source-recommended defaults
for a comparison condition; they have not been tuned for our dataset.

## Sampling settings

| Model | Mode | Temperature | Top-p | Top-k | Min-p | Source |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Qwen3-8B | Non-thinking | 0.7 | 0.8 | 20 | 0 | [Qwen3-8B model card](https://huggingface.co/Qwen/Qwen3-8B) |
| Llama 3.1 8B Instruct | Sampling | 0.6 | 0.9 | disabled (0 in Transformers) | 0 | [Meta Llama 3 reference implementation](https://github.com/meta-llama/llama-models/blob/main/models/llama3/generation.py) |
| Gemma 4 12B IT | Non-thinking | 1.0 | 0.95 | 64 | 0 | [Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4) |
| Gemma 4 31B IT | Non-thinking | 1.0 | 0.95 | 64 | 0 | [Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4) |

All four run with sampling enabled. `min_p=0` leaves min-p filtering inactive;
`repetition_penalty=1.0` applies no repetition adjustment. Qwen and both Gemmas
set `enable_thinking=false`. Llama has no corresponding mode switch in this
configuration.

The Llama source uses temperature 0.6 and top-p 0.9 as its generation defaults;
its reference sampler does not expose a top-k parameter. Our Transformers
configuration sets `top_k=0` to turn off top-k filtering, matching that behavior.

## Project-specific limits

These limits are experiment choices, not values recommended by the model
authors: `max_new_tokens=1024`, `max_sequence_tokens=8192`, seeds 0–4,
BF16 compute, and the project GPU/quantization choices. In particular, Qwen's
model card suggests a much larger output budget for general use; our smaller
budget keeps this comparison within the current Nexus resource plan. Gemma 4
12B runs in BF16; 31B uses bitsandbytes NF4 weights with BF16 compute to fit the
available single A6000. Treat the 31B results as a separate precision condition.

The separate shared draft profile in `configs/inference.json` is not a
vendor-recommended profile. It uses temperature 0.7, top-p 0.9, top-k 50,
min-p 0, and repetition penalty 1.0 for all models. The recent settings
comparison therefore tests the configured model-author/reference sampling
values against this common draft profile; it does not establish which settings
are optimal.

## Source notes

- Qwen's model card explicitly distinguishes thinking and non-thinking modes.
  The values above use its non-thinking recommendation because the run config
  disables thinking.
- Google's Gemma 4 model card gives one standardized sampling configuration for
  its models; the same values are used for 12B and 31B.
- Meta's reference implementation documents temperature and top-p defaults of
  0.6 and 0.9. Top-k is absent from that sampler, so `top_k=0` is our explicit
  Transformers equivalent for disabling top-k filtering, rather than a Meta
  recommended numeric value.
- Source pages checked on 2026-11-02. The run configs pin the exact model
  checkpoint revisions separately from these sampling references.
