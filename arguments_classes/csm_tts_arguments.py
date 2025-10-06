from dataclasses import dataclass, field


@dataclass
class CSMTTSHandlerArguments:
    csm_model_name: str = field(
        default="sesame/csm-1b",
        metadata={
            "help": "The pretrained CSM TTS model to use. Default is 'sesame/csm-1b'."
        },
    )
    csm_device: str = field(
        default="cuda",
        metadata={
            "help": "The device type on which the model will run. Default is 'cuda' for GPU acceleration."
        },
    )
    csm_torch_dtype: str = field(
        default="float16",
        metadata={
            "help": "The PyTorch data type for the model and input tensors. One of `float32` (full-precision), `float16` or `bfloat16` (both half-precision)."
        },
    )
    csm_compile_mode: str = field(
        default=None,
        metadata={
            "help": "Compile mode for torch compile. Either 'default', 'reduce-overhead' and 'max-autotune'. Default is None (no compilation)"
        },
    )
    csm_gen_max_new_tokens: int = field(
        default=1024,
        metadata={
            "help": "Maximum number of new tokens to generate in a single completion. Default is 1024."
        },
    )
    csm_speaker_id: int = field(
        default=0,
        metadata={
            "help": "Speaker ID to use for voice generation. Default is 0."
        },
    )
    csm_max_audio_length_ms: int = field(
        default=10000,
        metadata={
            "help": "Maximum audio length in milliseconds. Default is 10000 (10 seconds)."
        },
    )
    csm_sample_rate: int = field(
        default=24000,
        metadata={
            "help": "Sample rate for audio generation. CSM generates at 24kHz by default."
        },
    )
    csm_blocksize: int = field(
        default=512,
        metadata={
            "help": "Block size for audio streaming. Default is 512."
        },
    )