<div align="center">

# 🎉 Higgs TTS 3 is here — you no longer need this repo!

### **👉 Don't clone this repository to use the latest model.**

**Higgs TTS 3** is a standalone release and does **not** depend on the code here.
Just grab the weights or call the hosted API:

### 🤗 **[Hugging Face — bosonai/higgs-tts-3-4b](https://huggingface.co/bosonai/higgs-tts-3-4b)**
### 📖 **[Boson AI API — docs.boson.ai/models/higgs-tts](https://docs.boson.ai/models/higgs-tts/overview)**

_Conversational TTS across 100+ languages · zero-shot voice cloning · inline emotion / style / prosody control._

</div>

---

## Use Higgs TTS 3

### Option 1 — Boson AI API (no setup, no GPU)

Free, rate-limited public preview. Get a key at [boson.ai/workspace](https://boson.ai/workspace).

```bash
export BOSON_API_KEY=bai-xxxx

curl https://api.boson.ai/v1/audio/speech \
  -H "Authorization: Bearer $BOSON_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "higgs-tts-3", "input": "Hello, this is a test."}' \
  --output out.mp3
```

OpenAI-compatible; supports preset voices, zero-shot cloning, and streaming. The hosted API also serves the newer `higgs-tts-3.1`. Full reference: **[API docs](https://docs.boson.ai/models/higgs-tts/overview)**.

### Option 2 — Self-host the open weights

Weights: **[bosonai/higgs-tts-3-4b](https://huggingface.co/bosonai/higgs-tts-3-4b)**. We recommend serving with **[SGLang-Omni](https://github.com/sgl-project/sglang-omni)**:

```bash
export HF_TOKEN=hf_xxxxxxxxxxxxxxxx
hf download bosonai/higgs-tts-3-4b

sgl-omni serve --model-path bosonai/higgs-tts-3-4b --port 8000
```

Serving, voice-cloning, and streaming recipes are in the [model card](https://huggingface.co/bosonai/higgs-tts-3-4b) and the [SGLang-Omni cookbook](https://sgl-project.github.io/sglang-omni/cookbook/higgs_tts.html).

> [!NOTE]
> Higgs TTS 3 is released under the **Boson Higgs TTS 3 Research and Non-Commercial License**. Production / hosted / revenue-generating use requires a separate commercial license.

---

## Looking for Higgs TTS 2 / 2.5 (Higgs Audio v2 / v2.5)?

The full v2 / v2.5 documentation — installation, examples, technical details, and benchmarks — has moved to **[README_V2.md](./README_V2.md)**. Those models remain available: [Higgs TTS 2 (3B base)](https://huggingface.co/bosonai/higgs-tts-2-3b-base) on Hugging Face and the [Higgs TTS 2.5 blog](https://www.boson.ai/blog/higgs-tts-2.5).

## Model names

Each model has one name. Earlier names are listed here once; the old Hugging Face repo names redirect to the current ones.

| Model | Hosted API ID | Hugging Face | Earlier names |
|-------|---------------|--------------|---------------|
| Higgs TTS 3.1 | `higgs-tts-3.1` | — | — |
| Higgs TTS 3 | `higgs-tts-3` | [`bosonai/higgs-tts-3-4b`](https://huggingface.co/bosonai/higgs-tts-3-4b) | Higgs Audio v3, Higgs Audio v3 TTS, `higgs-audio-v3-tts`, `bosonai/higgs-audio-v3-tts-4b`, `bosonai/higgs-tts-v3-4b` |
| Higgs TTS 2.5 | — | — | Higgs Audio v2.5 |
| Higgs TTS 2 | — | [`bosonai/higgs-tts-2-3b-base`](https://huggingface.co/bosonai/higgs-tts-2-3b-base) | Higgs Audio v2, Higgs Audio v2 Generation, `bosonai/higgs-audio-v2-generation-3B-base` |

## Contribution and Support

For contribution and support guidelines, please see [SUPPORT_GUIDELINES.md](SUPPORT_GUIDELINES.md).

## We Are Hiring!

If you are passionate about multimodal AI, speech/audio models, or large-scale systems,
check out our open positions at [Boson AI Careers](https://jobs.lever.co/bosonai).

## Citation

```bibtex
@misc{bosonai_higgs_audio_tts_v3_2026,
  title  = {Higgs Audio v3 TTS: Conversational Speech for Voice AI from Boson AI},
  author = {Boson AI},
  year   = {2026},
  howpublished = {https://huggingface.co/bosonai/higgs-tts-3-4b},
}
```

## Third-Party Licenses

The `boson_multimodal/audio_processing/` directory contains code derived from third-party repositories, primarily from [xcodec](https://github.com/zhenye234/xcodec). See the [`LICENSE`](boson_multimodal/audio_processing/LICENSE) in that directory for attribution and licensing.
