#!/usr/bin/env python3
"""
Pre-download models for Docker build (used by Dockerfile.pre-built)

NOTE: This script is only needed if you're using Dockerfile.pre-built
For the recommended cache mounting approach, this script is not needed.
"""

import os
from transformers import AutoModelForCausalLM, AutoTokenizer, WhisperProcessor, WhisperForConditionalGeneration
from huggingface_hub import snapshot_download, login
import torch

def authenticate_huggingface():
    """Authenticate with HuggingFace using token from environment"""
    hf_token = os.getenv('HF_TOKEN')
    if not hf_token:
        raise ValueError("HF_TOKEN environment variable is required for downloading gated models (Llama 3.2)")
    
    print("Authenticating with HuggingFace...")
    login(token=hf_token)
    print("✓ HuggingFace authentication successful")

def download_llama_model():
    """Download Llama 3.2-1B model (gated - requires HF token)"""
    print("Downloading Llama 3.2-1B model...")
    model_name = "meta-llama/Llama-3.2-1B-Instruct"
    
    # Download tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_auth_token=True)
    print(f"✓ Tokenizer downloaded to: {tokenizer.name_or_path}")
    
    # Download model
    model = AutoModelForCausalLM.from_pretrained(
        model_name, 
        torch_dtype=torch.float16,
        trust_remote_code=True,
        use_auth_token=True
    )
    print(f"✓ Model downloaded")
    
    return model_name

def download_whisper_model():
    """Download Whisper model"""
    print("Downloading Whisper model...")
    model_name = "openai/whisper-base"  # You can change this to whisper-small, whisper-medium, etc.
    
    # Download processor and model
    processor = WhisperProcessor.from_pretrained(model_name)
    model = WhisperForConditionalGeneration.from_pretrained(model_name)
    
    print(f"✓ Whisper model downloaded")
    return model_name

def download_silero_vad():
    """Download Silero VAD model"""
    print("Downloading Silero VAD model...")
    # This will be downloaded by the VAD handler at runtime, but we can pre-cache it
    import torch
    torch.hub.load(repo_or_dir='snakers4/silero-vad',
                   model='silero_vad',
                   force_reload=False,
                   onnx=False)
    print("✓ Silero VAD model downloaded")

def main():
    print("Pre-downloading models for Docker build...")
    print("This will cache models in ~/.cache/huggingface/")
    
    # Create cache directory
    os.makedirs(os.path.expanduser("~/.cache/huggingface"), exist_ok=True)
    
    try:
        # Authenticate with HuggingFace first
        authenticate_huggingface()
        
        # Download models
        llama_model = download_llama_model()
        whisper_model = download_whisper_model()
        download_silero_vad()
        
        print("\n✅ All models downloaded successfully!")
        print(f"Llama model: {llama_model}")
        print(f"Whisper model: {whisper_model}")
        print("CSM model: Already available locally in csm/ folder")
        
        # Show cache size
        import subprocess
        result = subprocess.run(['du', '-sh', os.path.expanduser('~/.cache/huggingface')], 
                              capture_output=True, text=True)
        if result.returncode == 0:
            print(f"Total HuggingFace cache size: {result.stdout.strip().split()[0]}")
            
    except Exception as e:
        print(f"❌ Error downloading models: {e}")
        print("You may need to:")
        print("1. Set HF_TOKEN environment variable with your HuggingFace token")
        print("2. Ensure you have access to gated models (Llama 3.2)")
        print("3. Install required packages: pip install transformers torch")
        raise

if __name__ == "__main__":
    main()