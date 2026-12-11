import torch

from boson_multimodal.data_collator.higgs_audio_collator import HiggsAudioSampleCollator
from boson_multimodal.dataset.chatml_dataset import ChatMLDatasetSample


AUDIO_IN, AUDIO_OUT, AUDIO_OUT_BOS, AUDIO_EOS = 250, 251, 254, 253
NUM_CODEBOOKS = 4


def _make_collator():
    return HiggsAudioSampleCollator(
        whisper_processor=None,
        encode_whisper_embed=False,
        audio_in_token_id=AUDIO_IN,
        audio_out_token_id=AUDIO_OUT,
        audio_stream_bos_id=1024,
        audio_stream_eos_id=1025,
        pad_token_id=0,
        use_delay_pattern=True,
        audio_num_codebooks=NUM_CODEBOOKS,
        round_to=8,
    )


def _make_sample(train_audio_out=True):
    input_ids = torch.tensor([1, 2, AUDIO_OUT_BOS, AUDIO_OUT, AUDIO_EOS, 3])
    label_ids = input_ids.clone()
    if not train_audio_out:
        label_ids[3] = -100
    return ChatMLDatasetSample(
        input_ids=input_ids,
        label_ids=label_ids,
        audio_ids_concat=torch.randint(0, 1024, (NUM_CODEBOOKS, 6)),
        audio_ids_start=torch.tensor([0]),
        audio_waveforms_concat=None,
        audio_waveforms_start=None,
        audio_sample_rate=None,
        audio_speaker_indices=None,
    )


def test_collator_does_not_modify_sample_labels():
    collator = _make_collator()
    sample = _make_sample()
    original_label_ids = sample.label_ids.clone()
    batch = [sample]

    out = collator(batch)

    assert torch.equal(sample.label_ids, original_label_ids)
    assert batch[0] is sample
    # The returned labels still have the <|AUDIO_OUT|> position masked.
    assert out.label_ids[0, 3].item() == -100


def test_collating_same_sample_twice_keeps_audio_labels():
    # A map-style dataset that keeps its samples in memory returns the same objects every epoch.
    collator = _make_collator()
    sample = _make_sample()

    first = collator([sample])
    second = collator([sample])

    assert (first.label_audio_ids != -100).any()
    assert torch.equal(first.label_audio_ids, second.label_audio_ids)
    assert torch.equal(first.label_ids, second.label_ids)


def test_untrained_audio_out_segment_stays_masked():
    collator = _make_collator()
    out = collator([_make_sample(train_audio_out=False)])
    assert (out.label_audio_ids == -100).all()
