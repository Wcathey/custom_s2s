#!/usr/bin/env python3
"""
Test script for CSM integration with local model and speaker prompts
"""

import sys
import os
import threading
import torch
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add the project root to the path
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

def test_csm_integration():
    """Test CSM handler with local model and speaker prompts"""

    print("Testing CSM Integration...")
    print("=" * 50)

    try:
        # Import CSM handler
        from TTS.csm_handler import CSMTTSHandler
        import numpy as np
        print("✓ CSM Handler imported successfully")

        # Check if CUDA is available
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"✓ Using device: {device}")

        # Create mock queues and events for BaseHandler
        import queue
        stop_event = threading.Event()
        should_listen = threading.Event()
        queue_in = queue.Queue()
        queue_out = queue.Queue()

        # Initialize CSM handler with required BaseHandler parameters
        print("\nInitializing CSM Handler...")
        handler = CSMTTSHandler(
            stop_event=stop_event,
            queue_in=queue_in,
            queue_out=queue_out,
            setup_args=(should_listen,),
            setup_kwargs={
                'device': device,
                'use_local_model': True,
            }
        )

        print("✓ CSM Handler initialized successfully")
        print(f"✓ Generator sample rate: {handler.generator.sample_rate}")
        print(f"✓ Speaker prompt loaded: {len(handler.context) > 0 and handler.context[0] is not None}")
        print(f"✓ Context initialized with {len(handler.context)} segments")

        # Verify context is properly set up
        if handler.context:
            print(f"✓ Speaker prompt preview: '{handler.context[0].text[:50]}...'")

        # Test generation with a simple sentence
        print("\nTesting audio generation...")
        test_sentence = "Hello, this is a test of the CSM integration."

        # CSM handler yields a single audio tensor, not chunks
        audio_tensor = None
        for audio_output in handler.process(test_sentence):
            audio_tensor = audio_output
            print(f"✓ Received audio tensor: shape={audio_tensor.shape}, dtype={audio_tensor.dtype}")
            break  # CSM handler yields only one tensor

        if audio_tensor is not None:
            print(f"✓ Audio tensor shape: {audio_tensor.shape}")

            # Check if audio contains actual signal (not just silence)
            audio_energy = torch.sum(torch.abs(audio_tensor)).item()
            print(f"✓ Audio energy: {audio_energy}")

            if audio_energy > 0:
                print("\n" + "=" * 50)
                print("CSM Integration Test PASSED! ✓")
            else:
                print("\n⚠️  Audio tensor generated but contains only silence")
                return False
        else:
            print("\n❌ No audio tensor generated")
            return False

    except Exception as e:
        print(f"\n❌ CSM Integration Test FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False

    return True

if __name__ == "__main__":
    success = test_csm_integration()
    sys.exit(0 if success else 1)
