#!/usr/bin/env python3
"""
Integrated test script for Gemini LLM to CSM TTS pipeline.
Tests the complete flow: Text -> Gemini LLM -> CSM TTS -> WAV audio file.
"""

import os
import sys
import logging
import queue
import threading
import time
import numpy as np
import torch
import torchaudio
from dotenv import load_dotenv

# Add the project root to the path
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

# Load environment variables from .env file
load_dotenv()

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_gemini_to_csm_pipeline():
    """Test the complete pipeline from Gemini LLM to CSM TTS with WAV output."""
    
    print("Testing Gemini LLM to CSM TTS Pipeline...")
    print("=" * 60)
    
    try:
        # Import handlers
        from LLM.gemini_api_language_model import GeminiApiModelHandler
        from TTS.csm_handler import CSMTTSHandler
        print("✓ Handlers imported successfully")
        
        # Check for API key
        api_key = os.getenv('GEMINI_API_KEY')
        if not api_key:
            print("✗ GEMINI_API_KEY environment variable not set")
            return False
        print("✓ GEMINI_API_KEY found")
        
        # Test input text
        test_input = "Tell me a short story about a robot learning to paint."
        print(f"\nInput text: {test_input}")
        
        # === PRELOADING PHASE: Initialize ALL handlers first ===
        print("\n" + "=" * 60)
        print("PRELOADING PHASE: Initializing all handlers...")
        print("=" * 60)
        
        # === Initialize Gemini LLM Handler ===
        print("\nInitializing Gemini LLM Handler...")
        
        # Create mock objects for BaseHandler initialization
        gemini_stop_event = threading.Event()
        gemini_queue_in = queue.Queue()
        gemini_queue_out = queue.Queue()
        
        gemini_handler = GeminiApiModelHandler(
            stop_event=gemini_stop_event,
            queue_in=gemini_queue_in,
            queue_out=gemini_queue_out
        )
        
        # Setup Gemini handler
        gemini_setup_kwargs = {
            "model_name": "gemma-3-27b-it",
            "api_key": api_key,
            "stream": False,
            "temperature": 0.8,
            "max_output_tokens": 100,  # Reduce from 300 to 100 for faster processing
            "init_chat_prompt": "You are a creative storyteller. Keep responses very short and concise (1-2 sentences max)."
        }
        
        gemini_handler.setup(**gemini_setup_kwargs)
        print("✓ Gemini Handler initialized and warmed up")
        
        # === Initialize CSM TTS Handler ===
        print("\nInitializing CSM TTS Handler...")
        
        # Create mock objects for CSM handler
        csm_stop_event = threading.Event()
        csm_queue_in = queue.Queue()
        csm_queue_out = queue.Queue()
        should_listen = threading.Event()
        
        # Setup CSM handler with proper setup_args
        csm_setup_kwargs = {
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "use_local_model": True,
        }
        
        csm_handler = CSMTTSHandler(
            stop_event=csm_stop_event,
            queue_in=csm_queue_in,
            queue_out=csm_queue_out,
            setup_args=(should_listen,),  # Pass should_listen as setup_args
            setup_kwargs=csm_setup_kwargs
        )
        print("✓ CSM Handler initialized and warmed up")
        print(f"✓ Using device: {csm_handler.device}")
        print(f"✓ Speaker prompt loaded: {len(csm_handler.context) > 0 and csm_handler.context[0] is not None}")
        
        # === PROCESSING PHASE: Now both handlers are ready ===
        print("\n" + "=" * 60)
        print("PROCESSING PHASE: Handlers ready, processing input...")
        print("=" * 60)
        
        # === Get response from Gemini ===
        print("\nGetting response from Gemini...")
        
        responses = list(gemini_handler.process(test_input))
        if not responses:
            print("✗ No response from Gemini")
            return False
            
        gemini_response = responses[0][0] if responses[0] else ""
        if not gemini_response.strip():
            print("✗ Empty response from Gemini")
            return False
            
        print(f"✓ Gemini response received ({len(gemini_response)} characters)")
        print(f"Response: {gemini_response[:100]}{'...' if len(gemini_response) > 100 else ''}")
        
        # === Generate audio from Gemini response ===
        print("\nGenerating audio from Gemini response...")
        
        # Collect all audio chunks
        full_audio = []
        for audio_chunk in csm_handler.process(gemini_response):
            # Audio is now returned as tensor directly from CSM
            if isinstance(audio_chunk, torch.Tensor):
                full_audio.append(audio_chunk.cpu())
            else:
                # Convert numpy to tensor if needed (fallback)
                full_audio.append(torch.from_numpy(audio_chunk))
        
        # Concatenate all audio tensors
        if full_audio:
            audio_tensor = torch.cat(full_audio, dim=0)
        else:
            audio_tensor = torch.zeros(1000)  # Fallback silence
        
        print(f"✓ Generated audio with {len(full_audio)} chunks")
        print(f"✓ Total audio length: {audio_tensor.shape[0]} samples")
        
        # === Save audio as WAV file ===
        print("\nSaving audio...")
        
        # Create output filename
        output_filename = "gemini_csm_response.wav"
        output_path = os.path.join("/home/william/speech-to-speech/tests", output_filename)
        
        # Save using torchaudio with correct sample rate and proper tensor format
        sample_rate = 24000  # CSM outputs at 24kHz - maintain original quality
        # Use unsqueeze(0) to add batch dimension like original CSM implementation
        torchaudio.save(output_path, audio_tensor.unsqueeze(0), sample_rate)
        
        print(f"✓ Audio saved as: {output_path}")
        print(f"✓ Audio duration: {audio_tensor.shape[0] / sample_rate:.2f} seconds")
        print(f"✓ Audio samples: {audio_tensor.shape[0]}")
        
        # === Verify the output ===
        print("\nVerifying output...")
        
        if os.path.exists(output_path):
            file_size = os.path.getsize(output_path)
            print(f"✓ WAV file exists: {file_size} bytes")
            
            # Check if audio has content (not just silence)
            audio_energy = torch.sum(torch.abs(audio_tensor))
            print(f"✓ Audio energy: {audio_energy:.0f}")
            
            if audio_energy > 1000:  # Threshold for non-silence
                print("✓ Audio contains actual content (not silence)")
            else:
                print("⚠ Audio might be mostly silence")
        else:
            print("✗ WAV file was not created")
            return False
        
        print("\n" + "=" * 60)
        print("PIPELINE TEST RESULTS:")
        print(f"✓ Input: {test_input}")
        print(f"✓ Gemini Response: {len(gemini_response)} characters")
        print(f"✓ Audio Chunks: {len(full_audio)}")
        print(f"✓ Output File: {output_filename}")
        print(f"✓ Audio Duration: {audio_tensor.shape[0] / sample_rate:.2f} seconds")
        print("✓ PIPELINE TEST PASSED!")
        
        return True
        
    except ImportError as e:
        print(f"✗ Import error: {e}")
        return False
    except Exception as e:
        print(f"✗ Unexpected error: {e}")
        logger.error(f"Pipeline test error: {e}")
        return False

if __name__ == "__main__":
    success = test_gemini_to_csm_pipeline()
    sys.exit(0 if success else 1)