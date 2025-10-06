import os
import torch
import torchaudio
import logging
from baseHandler import BaseHandler
from rich.console import Console
from time import perf_counter
from typing import List
from dataclasses import dataclass

# Import from our local csm_runner
from .csm_runner.generator import load_csm_1b, Segment

# Disable Triton compilation
os.environ["NO_TORCH_COMPILE"] = "1"

logger = logging.getLogger(__name__)
console = Console()

# Speaker prompts - exactly like run_csm.py structure
SPEAKER_PROMPTS = {
    "conversational_a": {
        "text": (
            "like revising for an exam I'd have to try and like keep up the momentum because I'd "
            "start really early I'd be like okay I'm gonna start revising now and then like "
            "you're revising for ages and then I just like start losing steam I didn't do that "
            "for the exam we had recently to be fair that was a more of a last minute scenario "
            "but like yeah I'm trying to like yeah I noticed this yesterday that like Mondays I "
            "sort of start the day with this not like a panic but like a"
        ),
        "audio": None  # Will be set to local path in setup
    }
}

def load_prompt_audio(audio_path: str, target_sample_rate: int) -> torch.Tensor:
    """Load and resample audio - exactly like run_csm.py"""
    audio_tensor, sample_rate = torchaudio.load(audio_path)
    audio_tensor = audio_tensor.squeeze(0)
    # Resample is lazy so we can always call it
    audio_tensor = torchaudio.functional.resample(
        audio_tensor, orig_freq=sample_rate, new_freq=target_sample_rate
    )
    return audio_tensor

def prepare_prompt(text: str, speaker: int, audio_path: str, sample_rate: int) -> Segment:
    """Prepare a speaker prompt - exactly like run_csm.py"""
    audio_tensor = load_prompt_audio(audio_path, sample_rate)
    return Segment(text=text, speaker=speaker, audio=audio_tensor)

class CSMTTSHandler(BaseHandler):
    def setup(
        self,
        should_listen,
        model_name="sesame/csm-1b",
        device="cuda",
        torch_dtype="bfloat16",
        compile_mode=None,
        gen_kwargs={},
        speaker_id=0,
        use_local_model=True,
        speaker_name="conversational_a",
        max_audio_length_ms=120000,
        sample_rate=24000,
        blocksize=512,
    ):
        self.should_listen = should_listen
        self.device = device
        self.speaker_id = speaker_id

        # Select the best available device, skipping MPS due to float64 limitations
        if torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"
        logger.info(f"Using device: {device}")

        # Load model - exactly like run_csm.py
        if use_local_model:
            model_path = "/home/william/speech-to-speech/csm"
            logger.info(f"Loading CSM model from local path: {model_path}")
            generator = load_csm_1b(device=device, model_path=model_path)
        else:
            logger.info(f"Loading CSM model from HuggingFace: {model_name}")
            generator = load_csm_1b(device=device)

        # Store generator as instance variable for access in other methods
        self.generator = generator

        # Set up local audio path
        prompt_audio_path = os.path.join(os.path.dirname(__file__), "csm_runner", "conversational_a.wav")
        SPEAKER_PROMPTS["conversational_a"]["audio"] = prompt_audio_path

        # Prepare conversational_a prompt - exactly like run_csm.py
        prompt_a = prepare_prompt(
            SPEAKER_PROMPTS["conversational_a"]["text"],
            speaker_id,
            SPEAKER_PROMPTS["conversational_a"]["audio"],
            generator.sample_rate
        )
        logger.info("Loaded conversational_a speaker prompt")

        # Context for conversation - initialize with speaker prompt
        self.context: List[Segment] = [prompt_a]

        if compile_mode:
            logger.warning("Torch compilation is not yet supported for CSM. Ignoring compile_mode.")

        self.warmup()

    def warmup(self):
        logger.info(f"Warming up {self.__class__.__name__}")
        # Generate a very short test audio to warm up the model quickly
        try:
            test_audio = self.generator.generate(
                text="Hi",  # Minimal text for faster warmup
                speaker=self.speaker_id,
                context=self.context,
            )
            logger.info("CSM warmup completed successfully")
        except Exception as e:
            logger.warning(f"CSM warmup failed: {e}")

    def calculate_max_audio_length(self, text: str) -> int:
        """
        Calculate appropriate max_audio_length_ms based on text length.

        Uses average speaking rates:
        - Normal conversation: ~150-160 words per minute
        - With pauses and natural speech: ~120-140 words per minute
        - Safety buffer: 1.5x to ensure complete generation

        Args:
            text: The text to be converted to speech

        Returns:
            max_audio_length_ms: Maximum audio length in milliseconds
        """
        # Count words (simple split by whitespace)
        word_count = len(text.split())

        # Average speaking rate: 130 words per minute (conservative estimate)
        words_per_minute = 130

        # Calculate base duration in minutes
        base_duration_minutes = word_count / words_per_minute

        # Convert to milliseconds
        base_duration_ms = base_duration_minutes * 60 * 1000

        # Add safety buffer (1.5x) to ensure complete generation
        safety_buffer = 1.5
        calculated_length = int(base_duration_ms * safety_buffer)

        # Set reasonable bounds
        min_length = 3000   # Minimum 3 seconds for very short texts
        max_length = 120000 # Maximum 2 minutes to prevent runaway generation

        # Apply bounds
        final_length = max(min_length, min(calculated_length, max_length))

        logger.debug(f"Text length calculation: {word_count} words -> {final_length}ms "
                    f"(base: {int(base_duration_ms)}ms, with buffer: {calculated_length}ms)")

        return final_length

    def process(self, llm_sentence):
        language_code = None

        if isinstance(llm_sentence, tuple):
            llm_sentence, language_code = llm_sentence

        console.print(f"[green]ASSISTANT: {llm_sentence}")

        try:
            global pipeline_start
            if "pipeline_start" in globals():
                logger.info(f"Starting CSM generation: {perf_counter() - pipeline_start:.3f}")

            # Calculate dynamic max_audio_length_ms based on text length
            max_audio_length_ms = self.calculate_max_audio_length(llm_sentence)
            logger.info(f"Dynamic audio length for {len(llm_sentence.split())} words: {max_audio_length_ms}ms")

            # Generate audio - with dynamic length calculation
            audio_tensor = self.generator.generate(
                text=llm_sentence,
                speaker=self.speaker_id,
                context=self.context,
                max_audio_length_ms=max_audio_length_ms,
            )

            if "pipeline_start" in globals():
                logger.info(f"CSM generation complete: {perf_counter() - pipeline_start:.3f}")

            # Add generated segment to context - exactly like run_csm.py
            generated_segment = Segment(
                text=llm_sentence,
                speaker=self.speaker_id,
                audio=audio_tensor
            )
            self.context.append(generated_segment)

            # Yield the audio tensor directly
            yield audio_tensor

        except Exception as e:
            logger.error(f"Error in CSM generation: {e}")
            # Resume listening when error occurs
            self.should_listen.set()
            # Yield silence tensor in case of error
            silence = torch.zeros(1000, dtype=torch.float32, device=self.generator.device)
            yield silence
            return
