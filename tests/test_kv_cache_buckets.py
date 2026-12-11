from dataclasses import asdict

import pytest
import torch
from transformers.cache_utils import StaticCache

import boson_multimodal.serve.serve_engine as serve_engine_module
from boson_multimodal.data_collator.higgs_audio_collator import HiggsAudioSampleCollator
from boson_multimodal.dataset.chatml_dataset import ChatMLDatasetSample
from boson_multimodal.model.higgs_audio import HiggsAudioConfig, HiggsAudioModel


VOCAB = 300
AUDIO_IN, AUDIO_OUT, AUDIO_BOS, AUDIO_EOS, AUDIO_OUT_BOS, PAD = 250, 251, 252, 253, 254, 255
NUM_CODEBOOKS = 4
CODEBOOK_SIZE = 16


def _tiny_model(use_audio_out_self_attention=False, num_layers=2):
    torch.manual_seed(0)
    config = HiggsAudioConfig(
        text_config=dict(
            model_type="llama",
            vocab_size=VOCAB,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=num_layers,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=1024,
        ),
        audio_adapter_type="dual_ffn_fast_forward",
        audio_dual_ffn_layers=list(range(num_layers)),
        encode_whisper_embed=False,
        encode_audio_in_tokens=True,
        skip_audio_tower=True,
        use_delay_pattern=True,
        use_audio_out_self_attention=use_audio_out_self_attention,
        audio_num_codebooks=NUM_CODEBOOKS,
        audio_codebook_size=CODEBOOK_SIZE,
        audio_stream_bos_id=CODEBOOK_SIZE,
        audio_stream_eos_id=CODEBOOK_SIZE + 1,
        audio_in_token_idx=AUDIO_IN,
        audio_out_token_idx=AUDIO_OUT,
        pad_token_id=PAD,
        audio_out_bos_token_id=AUDIO_OUT_BOS,
        audio_eos_token_id=AUDIO_EOS,
    )
    config._attn_implementation = "sdpa"
    model = HiggsAudioModel(config).eval()
    model.audio_out_bos_token_id = AUDIO_OUT_BOS
    model.audio_eos_token_id = AUDIO_EOS
    return model


def _voice_clone_inputs():
    """A prompt with one reference audio-out segment that ends with <|audio_out_bos|>."""
    collator = HiggsAudioSampleCollator(
        whisper_processor=None,
        encode_whisper_embed=False,
        audio_in_token_id=AUDIO_IN,
        audio_out_token_id=AUDIO_OUT,
        audio_stream_bos_id=CODEBOOK_SIZE,
        audio_stream_eos_id=CODEBOOK_SIZE + 1,
        pad_token_id=PAD,
        return_audio_in_tokens=True,
        use_delay_pattern=True,
        audio_num_codebooks=NUM_CODEBOOKS,
        round_to=1,
    )
    torch.manual_seed(1)
    input_ids = [1, 2, 3, AUDIO_OUT_BOS, AUDIO_OUT, AUDIO_EOS, 7, 8, 9, AUDIO_OUT_BOS]
    sample = ChatMLDatasetSample(
        input_ids=torch.LongTensor(input_ids),
        label_ids=None,
        audio_ids_concat=torch.randint(0, CODEBOOK_SIZE, (NUM_CODEBOOKS, 40)),
        audio_ids_start=torch.tensor([0]),
        audio_waveforms_concat=None,
        audio_waveforms_start=None,
        audio_sample_rate=None,
        audio_speaker_indices=None,
    )
    inputs = asdict(collator([sample]))
    for key in ["label_ids", "label_audio_ids", "reward", "audio_out_ids_start_group_loc"]:
        inputs.pop(key)
    return inputs


def _static_caches(model, lengths, num_layers):
    cache_config = model.config.text_config.__class__(**model.config.text_config.to_dict())
    cache_config.num_hidden_layers = num_layers
    return {
        length: StaticCache(config=cache_config, batch_size=1, max_cache_len=length, device="cpu", dtype=model.dtype)
        for length in sorted(lengths)
    }


def _attention_layer_indices(model):
    return sorted(
        module.layer_idx
        for name, module in model.named_modules()
        if name.endswith("self_attn") or name.endswith("audio_attn")
    )


@pytest.mark.parametrize("use_audio_out_self_attention", [False, True])
def test_num_kv_cache_layers_matches_attention_layers(use_audio_out_self_attention):
    model = _tiny_model(use_audio_out_self_attention=use_audio_out_self_attention, num_layers=3)
    indices = _attention_layer_indices(model)
    assert indices == list(range(len(indices)))
    assert model.num_kv_cache_layers == len(indices)
    expected = 6 if use_audio_out_self_attention else 3
    assert model.num_kv_cache_layers == expected


@pytest.mark.parametrize("use_audio_out_self_attention", [False, True])
def test_bucket_promotion_with_right_sized_caches(use_audio_out_self_attention):
    model = _tiny_model(use_audio_out_self_attention=use_audio_out_self_attention)
    inputs = _voice_clone_inputs()
    num_layers = len(_attention_layer_indices(model))
    # The prompt expands to ~53 positions, so generation starts in the 64 bucket and must move to the 128 one.
    caches = _static_caches(model, [64, 128], num_layers)
    kwargs = dict(max_new_tokens=40, do_sample=False, ras_win_len=None, use_cache=True)

    reference = model.generate(**inputs, **kwargs)
    with_buckets = model.generate(**inputs, past_key_values_buckets=caches, **kwargs)

    assert model.current_past_key_values_bucket == 128
    assert torch.equal(reference[0], with_buckets[0])
    assert len(reference[1]) == len(with_buckets[1])
    for ref_audio, bucket_audio in zip(reference[1], with_buckets[1]):
        assert torch.equal(ref_audio, bucket_audio)


def test_serve_engine_allocates_one_cache_slot_per_attention_layer(monkeypatch):
    model = _tiny_model(num_layers=3)

    class _Tokenizer:
        def convert_tokens_to_ids(self, token):
            return {"<|audio_out_bos|>": AUDIO_OUT_BOS, "<|audio_eos|>": AUDIO_EOS}[token]

    class _AudioTokenizer:
        tps = 25
        sampling_rate = 24000

    monkeypatch.setattr(serve_engine_module.HiggsAudioModel, "from_pretrained", lambda *a, **k: model)
    monkeypatch.setattr(serve_engine_module.AutoTokenizer, "from_pretrained", lambda *a, **k: _Tokenizer())
    monkeypatch.setattr(serve_engine_module, "load_higgs_audio_tokenizer", lambda *a, **k: _AudioTokenizer())

    engine = serve_engine_module.HiggsAudioServeEngine("model", "audio_tokenizer", device="cpu", kv_cache_lengths=[64])

    assert len(engine.kv_caches[64].key_cache) == len(_attention_layer_indices(model)) == 3
