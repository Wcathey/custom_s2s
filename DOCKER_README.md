# TalkWAI Docker Setup

## Overview
This Docker setup provides a containerized speech-to-speech pipeline using:
- **STT**: Whisper (OpenAI)
- **LLM**: Llama 3.2-1B-Instruct (Meta)
- **TTS**: CSM (Conversational Speech Model)

The pipeline is optimized for AMD64 architecture with CUDA support and designed for cloud GPU deployment.

## Container Group
**Container Group Name**: `talkwai`

## Model Handling Strategy

### Recommended Approach: Cache Mounting (Default)
- **Pros**: Uses your existing downloaded models, no duplicate downloads, faster startup
- **Cons**: Requires existing HuggingFace cache directory
- **Use Case**: When you already have models downloaded locally (recommended)

### Alternative: Pre-built Models (`Dockerfile.pre-built`)
- **Pros**: Self-contained image, no external dependencies
- **Cons**: Larger image size (~15-20GB), longer build time, duplicate downloads
- **Use Case**: When you need a completely self-contained image

### Model Details:
- **Llama 3.2-1B-Instruct**: ~2.5GB (uses your existing cache)
- **Whisper-base**: ~290MB (uses your existing cache)
- **CSM Model**: ~19GB (included locally in `csm/` folder)
- **Silero VAD**: ~40MB (downloaded from torch.hub)

## Quick Start

### Prerequisites
**Important**: You need a HuggingFace token to download gated models (Llama 3.2-1B-Instruct).

1. Get your HuggingFace token from: https://huggingface.co/settings/tokens
2. Request access to Llama 3.2-1B-Instruct: https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct
3. Set your token as environment variable:
   ```bash
   export HF_TOKEN=your_huggingface_token_here
   ```

### Docker Registry Authentication (For Pushing Images)

If you plan to push images to Docker Hub, set up your Docker credentials:

1. Set up your environment variables in `.env` (copy from `.env.example`):
   ```bash
   DOCKER_USERNAME=your_docker_username_here
   DOCKER_ACCESS_TOKEN=your_docker_access_token_here
   ```

2. Login to Docker Hub:
   ```bash
   docker login -u $DOCKER_USERNAME
   ```
   When prompted, enter your `DOCKER_ACCESS_TOKEN`.

   Or use the token directly:
   ```bash
   echo $DOCKER_ACCESS_TOKEN | docker login -u $DOCKER_USERNAME --password-stdin
   ```

### Option 1: Cache Mounting (Recommended)
```bash
# Build the image (fast build, no model downloads)
docker build -t talkwai:latest .

# Run with your existing HuggingFace cache mounted
docker run -d \
  --name talkwai \
  --gpus all \
  -p 12345:12345 \
  -p 12346:12346 \
  -e HF_TOKEN=$HF_TOKEN \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  talkwai:latest
```

### Option 2: Pre-built Models (Self-contained)
```bash
# Build with models included (requires HF_TOKEN, longer build)
docker build -f Dockerfile.pre-built --build-arg HF_TOKEN=$HF_TOKEN -t talkwai:pre-built .

# Run container (no cache mounting needed)
docker run -d \
  --name talkwai \
  --gpus all \
  -p 12345:12345 \
  -p 12346:12346 \
  talkwai:pre-built
```

### Using Docker Compose
```bash
# Set your HF_TOKEN first
export HF_TOKEN=your_huggingface_token_here

# Build and run with cache mounting (recommended)
docker-compose up --build

# The docker-compose.yml automatically mounts ~/.cache/huggingface
```

## Environment Variables

### Required for Runtime (Cache Mounting)
- `HF_TOKEN`: Your HuggingFace access token (required for downloading gated models at runtime)

### Required for Build (Pre-built Models)
- `HF_TOKEN`: Your HuggingFace access token (required for downloading models during build with `Dockerfile.pre-built`)

### Optional Runtime Variables
- `TORCHINDUCTOR_CACHE_DIR`: Directory for PyTorch compilation cache (default: `/usr/src/app/tmp`)
- `PYTHONUNBUFFERED`: Ensures Python output is not buffered (default: `1`)
- `CUDA_VISIBLE_DEVICES`: Control which GPUs are visible to the container

### Getting HuggingFace Token
1. Visit: https://huggingface.co/settings/tokens
2. Create a new token with "Read" permissions
3. Request access to gated models:
   - Llama 3.2-1B-Instruct: https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct
4. Wait for approval (usually instant for Llama 3.2)

## Configuration Options

### Model Configuration

The pipeline uses the following default models:
- **STT**: Whisper (faster-whisper implementation)
- **LLM**: meta-llama/Llama-3.2-1B-Instruct
- **TTS**: CSM (Conversational Speech Model)

### Runtime Arguments

You can customize the pipeline behavior by modifying the command arguments:

```bash
docker run --gpus all -p 12345:12345 -p 12346:12346 talkwai:latest \
  python s2s_pipeline.py \
  --stt whisper \
  --llm transformers \
  --tts csm \
  --lm_model_name meta-llama/Llama-3.2-1B-Instruct \
  --recv_host 0.0.0.0 \
  --send_host 0.0.0.0 \
  --init_chat_role system \
  --init_chat_prompt "Your custom system prompt here"
```

## Salad.com Deployment

### Container Configuration

When deploying to Salad.com, use these settings:

1. **Image Source**: Your built Docker image (push to Docker Hub or container registry)
2. **Container Group Name**: `talkwai`
3. **Replica Count**: 1
4. **CPU**: 4 cores minimum
5. **Memory**: 8GB minimum
6. **GPU**: RTX series with 26GB+ VRAM

### Environment Variables for Salad

```
PYTHONUNBUFFERED=1
TORCHINDUCTOR_CACHE_DIR=/usr/src/app/tmp
CUDA_VISIBLE_DEVICES=0
```

### Port Configuration

- **Container Port 12345**: Receiver (TCP)
- **Container Port 12346**: Sender (TCP)
- **Expose both ports** for external access

### Startup Command

```
python s2s_pipeline.py --stt whisper --llm transformers --tts csm --lm_model_name meta-llama/Llama-3.2-1B-Instruct --recv_host 0.0.0.0 --send_host 0.0.0.0 --init_chat_role system --init_chat_prompt "You are a helpful and friendly AI assistant. You are polite, respectful, and aim to provide concise responses of less than 20 words."
```

## Volume Mounts

For persistent caching and better performance:

```bash
-v /path/to/cache:/root/.cache
-v /path/to/tmp:/usr/src/app/tmp
```

## Networking

The pipeline uses two TCP ports:
- **Port 12345**: Receives audio input
- **Port 12346**: Sends audio output

Ensure both ports are accessible from your client applications.

## Performance Optimization

### GPU Memory Management

The pipeline is optimized for 26GB GPU memory:
- Llama 3.2-1B model: ~2-4GB VRAM
- Whisper model: ~1-2GB VRAM  
- CSM TTS model: ~4-6GB VRAM
- Remaining memory for processing buffers

### Compilation Cache

The container uses torch compilation caching to improve startup times on subsequent runs. The cache is stored in `/usr/src/app/tmp`.

## Troubleshooting

### Common Issues

1. **GPU Not Detected**
   - Ensure NVIDIA Docker runtime is installed
   - Check `nvidia-smi` works in container
   - Verify `--gpus all` flag is used

2. **Model Download Failures**
   - Check internet connectivity
   - Verify HuggingFace Hub access
   - Ensure sufficient disk space

3. **Memory Issues**
   - Monitor GPU memory usage
   - Reduce batch sizes if needed
   - Check system RAM availability

### Logs

View container logs:
```bash
docker logs talkwai
```

### Health Check

Test the pipeline endpoints:
```bash
# Check if ports are listening
netstat -tlnp | grep -E ':(12345|12346)'
```

## Development

### Local Development

1. Clone the repository
2. Build the development image:
   ```bash
   docker-compose build
   ```
3. Run with live code mounting:
   ```bash
   docker-compose up
   ```

### Debugging

For debugging, run the container interactively:
```bash
docker run -it --gpus all --entrypoint /bin/bash talkwai:latest
```

## Security Considerations

- The container runs as root (required for GPU access)
- Ports 12345 and 12346 are exposed - secure appropriately
- Model files are cached locally - ensure sufficient storage
- Consider using secrets management for API keys if needed

## Support

For issues and questions:
1. Check the logs for error messages
2. Verify GPU and memory requirements
3. Ensure all ports are properly exposed
4. Test with minimal configuration first