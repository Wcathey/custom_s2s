# Use PyTorch base image with CUDA support for AMD64
FROM --platform=linux/amd64 pytorch/pytorch:2.4.0-cuda12.1-cudnn9-devel

ENV PYTHONUNBUFFERED=1
ENV DEBIAN_FRONTEND=noninteractive

WORKDIR /usr/src/app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    wget \
    curl \
    build-essential \
    portaudio19-dev \
    && rm -rf /var/lib/apt/lists/*

# Create optimized requirements for trimmed pipeline
COPY requirements_docker.txt ./
RUN pip install --no-cache-dir -r requirements_docker.txt

# Copy only necessary files for the trimmed pipeline
COPY baseHandler.py ./
COPY s2s_pipeline.py ./
COPY utils/ ./utils/
COPY VAD/ ./VAD/
COPY STT/whisper_stt_handler.py ./STT/
COPY LLM/language_model.py ./LLM/
COPY LLM/chat.py ./LLM/
COPY TTS/csm_handler.py ./TTS/
COPY TTS/csm_runner/ ./TTS/csm_runner/
COPY connections/ ./connections/
COPY arguments_classes/module_arguments.py ./arguments_classes/
COPY arguments_classes/socket_receiver_arguments.py ./arguments_classes/
COPY arguments_classes/socket_sender_arguments.py ./arguments_classes/
COPY arguments_classes/vad_arguments.py ./arguments_classes/
COPY arguments_classes/whisper_stt_arguments.py ./arguments_classes/
COPY arguments_classes/language_model_arguments.py ./arguments_classes/
COPY arguments_classes/csm_tts_arguments.py ./arguments_classes/
COPY csm/ ./csm/

# Create necessary directories
RUN mkdir -p /root/.cache/torch/hub
RUN mkdir -p /usr/src/app/tmp

# Set environment variables for torch compilation cache
ENV TORCHINDUCTOR_CACHE_DIR=/usr/src/app/tmp

# Expose ports for communication
EXPOSE 12345 12346

# Default command to run the pipeline with Llama 3.2-1B
# This Dockerfile uses cache mounting for optimal performance - mount your existing
# HuggingFace cache with: -v ~/.cache/huggingface:/root/.cache/huggingface
# Requires HF_TOKEN environment variable for gated models
CMD ["python", "s2s_pipeline.py", \
     "--stt", "whisper", \
     "--llm", "transformers", \
     "--tts", "csm", \
     "--lm_model_name", "meta-llama/Llama-3.2-1B-Instruct", \
     "--recv_host", "0.0.0.0", \
     "--send_host", "0.0.0.0", \
     "--init_chat_role", "system", \
     "--init_chat_prompt", "You are a helpful and friendly AI assistant. You are polite, respectful, and aim to provide concise responses of less than 20 words."]
