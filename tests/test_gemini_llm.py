#!/usr/bin/env python3
"""
Test script for Gemini LLM integration.
Tests API key functionality and response generation with multiple text inputs.
"""

import os
import sys
import logging
import queue
import threading
import time
from dotenv import load_dotenv

# Add the project root to the path
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

# Load environment variables from .env file
load_dotenv()

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_gemini_llm():
    """Test Gemini LLM with API key verification and multiple text inputs."""

    print("Testing Gemini LLM Integration...")
    print("=" * 50)

    try:
        # Import the Gemini handler
        from LLM.gemini_api_language_model import GeminiApiModelHandler
        print("✓ Gemini Handler imported successfully")

        # Check for API key
        api_key = os.getenv('GEMINI_API_KEY')
        if not api_key:
            print("✗ GEMINI_API_KEY environment variable not set")
            print("Please set your Gemini API key: export GEMINI_API_KEY='your_key_here'")
            return False
        print("✓ GEMINI_API_KEY found")

        # Create mock objects for BaseHandler initialization
        stop_event = threading.Event()
        queue_in = queue.Queue()
        queue_out = queue.Queue()

        # Initialize the handler
        print("\nInitializing Gemini Handler...")
        handler = GeminiApiModelHandler(
            stop_event=stop_event,
            queue_in=queue_in,
            queue_out=queue_out
        )

        # Setup the handler with configuration
        setup_kwargs = {
            "model_name": "gemma-3-27b-it",  # Use the correct Gemma model
            "api_key": api_key,
            "stream": False,  # Use non-streaming for simpler testing
            "temperature": 0.7,
            "max_output_tokens": 512,
            "init_chat_prompt": "You are a helpful AI assistant. Please provide clear and concise responses."
        }

        handler.setup(**setup_kwargs)
        print("✓ Gemini Handler initialized successfully")
        print(f"✓ Model: {handler.model_name}")
        print(f"✓ Temperature: {handler.temperature}")
        print(f"✓ Max tokens: {handler.max_output_tokens}")

        # Test inputs
        test_inputs = [
            "What is the capital of France?",
            "Explain quantum computing in simple terms.",
            "Write a short poem about artificial intelligence."
        ]

        print("\nTesting response generation...")
        print("-" * 30)

        success_count = 0

        for i, user_input in enumerate(test_inputs, 1):
            try:
                print(f"\nTest {i}:")
                print(f"User said: {user_input}")

                # Process the input and get response
                responses = list(handler.process(user_input))

                if responses:
                    # Get the response text (first element of tuple)
                    response_text = responses[0][0] if responses[0] else "No response"
                    print(f"Gemini response: {response_text}")

                    if response_text and response_text.strip():
                        print("✓ Response generated successfully")
                        success_count += 1
                    else:
                        print("✗ Empty response received")
                else:
                    print("✗ No response received")

            except Exception as e:
                print(f"✗ Error processing input {i}: {e}")
                logger.error(f"Error in test {i}: {e}")

            # Small delay between requests
            time.sleep(1)

        print("\n" + "=" * 50)
        print(f"Gemini LLM Test Results:")
        print(f"✓ Successful responses: {success_count}/{len(test_inputs)}")

        if success_count == len(test_inputs):
            print("✓ All tests PASSED! Gemini LLM is working correctly.")
            return True
        elif success_count > 0:
            print("⚠ Partial success - some tests failed")
            return False
        else:
            print("✗ All tests FAILED")
            return False

    except ImportError as e:
        print(f"✗ Import error: {e}")
        print("Make sure all dependencies are installed")
        return False
    except Exception as e:
        print(f"✗ Unexpected error: {e}")
        logger.error(f"Unexpected error in Gemini test: {e}")
        return False

if __name__ == "__main__":
    success = test_gemini_llm()
    sys.exit(0 if success else 1)