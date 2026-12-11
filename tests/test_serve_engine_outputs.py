import numpy as np
import pytest
import torch

from boson_multimodal.data_types import ChatMLSample, Message
from boson_multimodal.model.higgs_audio.utils import build_delay_pattern_mask, revert_delay_pattern
from boson_multimodal.serve.serve_engine import HiggsAudioServeEngine


NUM_CODEBOOKS = 8
CODEBOOK_SIZE = 1024
AUDIO_BOS, AUDIO_EOS = CODEBOOK_SIZE, CODEBOOK_SIZE + 1
SAMPLES_PER_FRAME = 960
PROMPT = torch.tensor([[1, 2, 3, 4]])


class _TextTokenizer:
    def decode(self, ids):
        return " ".join(str(int(i)) for i in ids)

    def __len__(self):
        return 300


class _AudioTokenizer:
    sampling_rate = 24000

    def __init__(self):
        self.decoded_shapes = []

    def decode(self, vq_code):
        # Like the real codec, refuse empty inputs (its convolutions need at least one frame).
        assert vq_code.shape[-1] > 0, "decode() called with zero frames"
        self.decoded_shapes.append(tuple(vq_code.shape))
        return np.zeros((1, 1, vq_code.shape[-1] * SAMPLES_PER_FRAME), dtype=np.float32)


class _Model:
    def __init__(self, text_tokens, audio_segments):
        self.text_tokens = text_tokens
        self.audio_segments = audio_segments

    def generate(self, **kwargs):
        return torch.cat([PROMPT, torch.tensor([self.text_tokens])], dim=1), self.audio_segments


def _make_engine(text_tokens, audio_segments):
    engine = HiggsAudioServeEngine.__new__(HiggsAudioServeEngine)
    engine.model = _Model(text_tokens, audio_segments)
    engine.tokenizer = _TextTokenizer()
    engine.audio_tokenizer = _AudioTokenizer()
    engine.audio_codebook_size = CODEBOOK_SIZE
    engine.kv_caches = {}
    engine._prepare_inputs = lambda *args, **kwargs: {"input_ids": PROMPT}
    return engine


def _delayed_segment(num_frames, seed=0):
    """An audio segment the way `HiggsAudioModel._sample` returns it: bos + frames + eos, in delay pattern."""
    generator = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, CODEBOOK_SIZE, (NUM_CODEBOOKS, num_frames), generator=generator)
    codes = torch.cat(
        [
            torch.full((NUM_CODEBOOKS, 1), AUDIO_BOS),
            codes,
            torch.full((NUM_CODEBOOKS, 1), AUDIO_EOS),
        ],
        dim=1,
    )
    return build_delay_pattern_mask(codes.unsqueeze(0), bos_token_id=AUDIO_BOS, pad_token_id=AUDIO_EOS)[0][0]


def _generate(engine):
    return engine.generate(ChatMLSample(messages=[Message(role="user", content="hi")]), max_new_tokens=16)


@pytest.mark.parametrize("length", [1, 4, 6, 7, 8, 9, 12])
def test_revert_delay_pattern_short_inputs_have_consistent_shape(length):
    data = torch.arange(NUM_CODEBOOKS * length).view(NUM_CODEBOOKS, length)
    out = revert_delay_pattern(data)
    assert out.shape == (NUM_CODEBOOKS, max(length - NUM_CODEBOOKS + 1, 0))
    for i in range(NUM_CODEBOOKS):
        assert torch.equal(out[i], data[i, i : i + out.shape[1]])


def test_revert_delay_pattern_round_trip():
    codes = torch.randint(0, CODEBOOK_SIZE, (1, NUM_CODEBOOKS, 5))
    delayed = build_delay_pattern_mask(codes, bos_token_id=AUDIO_BOS, pad_token_id=AUDIO_EOS)[0][0]
    assert torch.equal(revert_delay_pattern(delayed), codes[0])


def test_generate_text_only_response():
    engine = _make_engine(text_tokens=[11, 12, 13], audio_segments=[])

    response = _generate(engine)

    assert response.audio is None
    assert response.generated_audio_tokens is None
    assert response.generated_text == "11 12 13"
    assert response.usage["completion_tokens"] == 3
    assert response.usage["total_tokens"] == 4 + 3


def test_generate_skips_audio_segment_without_frames():
    # The model closed the audio stream right after opening it: only the bos / eos frames are present.
    engine = _make_engine(text_tokens=[251, 253], audio_segments=[_delayed_segment(0)])

    response = _generate(engine)

    assert response.audio is None
    assert engine.audio_tokenizer.decoded_shapes == []


def test_generate_counts_all_audio_segments():
    segments = [_delayed_segment(5, seed=0), _delayed_segment(3, seed=1)]
    engine = _make_engine(text_tokens=[251, 253, 251, 253], audio_segments=segments)

    response = _generate(engine)

    assert engine.audio_tokenizer.decoded_shapes == [(1, NUM_CODEBOOKS, 5), (1, NUM_CODEBOOKS, 3)]
    assert response.audio.shape == ((5 + 3) * SAMPLES_PER_FRAME,)
    assert np.array_equal(response.generated_audio_tokens, segments[0].numpy())
    num_audio_tokens = segments[0].shape[1] + segments[1].shape[1]
    assert response.usage["completion_tokens"] == 4 + num_audio_tokens
