#!/usr/bin/env python3
"""
Dedicated Streaming Server for Speech-to-Speech Pipeline
Uses: faster_whisper (STT) + llama 3.2 (LLM) + CSM (TTS)
Uses existing socket connections for compatibility with listen_and_play.py client
"""

import logging
import numpy as np
from queue import Queue
from threading import Event
from pathlib import Path
import sys
import argparse

# Add the current directory to Python path for imports
CURRENT_DIR = Path(__file__).resolve().parent
sys.path.append(str(CURRENT_DIR))

from VAD.vad_handler import VADHandler
from STT.faster_whisper_handler import FasterWhisperSTTHandler
from LLM.language_model import LanguageModelHandler
from TTS.csm_handler import CSMTTSHandler
from connections.socket_receiver import SocketReceiver
from connections.socket_sender import SocketSender
from utils.thread_manager import ThreadManager

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class StreamingServer:
    def __init__(self, recv_host="0.0.0.0", recv_port=12345, send_host="0.0.0.0", send_port=12346, chunk_size=1024):
        self.recv_host = recv_host
        self.recv_port = recv_port
        self.send_host = send_host
        self.send_port = send_port
        self.chunk_size = chunk_size
        
        # Initialize queues and events
        self.stop_event = Event()
        self.should_listen = Event()
        self.recv_audio_chunks_queue = Queue()
        self.send_audio_chunks_queue = Queue()
        self.spoken_prompt_queue = Queue()
        self.text_prompt_queue = Queue()
        self.lm_response_queue = Queue()
        
        # Initialize handlers
        self.setup_handlers()
        
    def setup_handlers(self):
        """Initialize the speech-to-speech pipeline handlers"""
        logger.info("Setting up pipeline handlers...")
        
        # Socket communication handlers
        self.socket_receiver = SocketReceiver(
            stop_event=self.stop_event,
            queue_out=self.recv_audio_chunks_queue,
            should_listen=self.should_listen,
            host=self.recv_host,
            port=self.recv_port,
            chunk_size=self.chunk_size,
        )
        
        self.socket_sender = SocketSender(
            stop_event=self.stop_event,
            queue_in=self.send_audio_chunks_queue,
            host=self.send_host,
            port=self.send_port,
        )
        
        # VAD Handler
        self.vad_handler = VADHandler(
            stop_event=self.stop_event,
            queue_in=self.recv_audio_chunks_queue,
            queue_out=self.spoken_prompt_queue,
            setup_args=(self.should_listen,),
            setup_kwargs={
                "thresh": 0.3,
                "sample_rate": 16000,
                "min_silence_ms": 1000,
                "min_speech_ms": 500,
                "max_speech_ms": float("inf"),
                "speech_pad_ms": 30,
            }
        )
        
        # Faster Whisper STT Handler
        self.stt_handler = FasterWhisperSTTHandler(
            stop_event=self.stop_event,
            queue_in=self.spoken_prompt_queue,
            queue_out=self.text_prompt_queue,
            setup_args=(),
            setup_kwargs={
                "model_name": "distil-whisper/distil-large-v3",
                "device": "auto",
                "compute_type": "float16",
                "language": "en",
            }
        )
        
        # Language Model Handler (Llama 3.2)
        self.llm_handler = LanguageModelHandler(
            stop_event=self.stop_event,
            queue_in=self.text_prompt_queue,
            queue_out=self.lm_response_queue,
            setup_args=(),
            setup_kwargs={
                "model_name": "meta-llama/Llama-3.2-1B-Instruct",
                "device": "auto",
                "torch_dtype": "float16",
                "trust_remote_code": True,
                "use_fast": True,
                "init_chat_role": "system",
                "init_chat_prompt": "You are a helpful AI assistant. Keep your responses concise and conversational.",
            }
        )
        
        # CSM TTS Handler
        self.tts_handler = CSMTTSHandler(
            stop_event=self.stop_event,
            queue_in=self.lm_response_queue,
            queue_out=self.send_audio_chunks_queue,
            setup_args=(self.should_listen,),
            setup_kwargs={
                "csm_model_name": "facebook/seamless-m4t-v2-large",
                "csm_device": "auto",
                "csm_torch_dtype": "float16",
                "csm_compile_mode": None,
                "csm_gen_max_new_tokens": 2048,
                "csm_speaker_id": 0,
                "csm_max_audio_length_ms": 10000,
                "csm_sample_rate": 16000,
                "csm_blocksize": 512,
            }
        )
        
        # Create thread manager with all handlers
        self.pipeline_manager = ThreadManager([
            self.socket_receiver,
            self.socket_sender,
            self.vad_handler,
            self.stt_handler, 
            self.llm_handler,
            self.tts_handler
        ])
        
    def start_pipeline(self):
        """Start the speech processing pipeline"""
        logger.info("Starting speech-to-speech pipeline...")
        self.should_listen.set()
        self.pipeline_manager.start()
        
    def stop_pipeline(self):
        """Stop the speech processing pipeline"""
        logger.info("Stopping speech-to-speech pipeline...")
        self.stop_event.set()
        self.pipeline_manager.stop()
        
    def run(self):
        """Run the streaming server"""
        logger.info(f"Starting streaming server on {self.recv_host}:{self.recv_port} (recv) and {self.send_host}:{self.send_port} (send)")
        
        try:
            self.start_pipeline()
            logger.info("Server is running. Press Ctrl+C to stop.")
            
            # Keep the main thread alive
            while not self.stop_event.is_set():
                try:
                    self.stop_event.wait(1.0)
                except KeyboardInterrupt:
                    logger.info("Server shutdown requested")
                    break
                    
        except Exception as e:
            logger.error(f"Server error: {e}")
        finally:
            self.stop_pipeline()

def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="Streaming Speech-to-Speech Server")
    parser.add_argument("--recv-host", default="0.0.0.0", help="Receiver host (default: 0.0.0.0)")
    parser.add_argument("--recv-port", type=int, default=12345, help="Receiver port (default: 12345)")
    parser.add_argument("--send-host", default="0.0.0.0", help="Sender host (default: 0.0.0.0)")
    parser.add_argument("--send-port", type=int, default=12346, help="Sender port (default: 12346)")
    parser.add_argument("--chunk-size", type=int, default=1024, help="Audio chunk size (default: 1024)")
    parser.add_argument("--log-level", default="INFO", help="Logging level (default: INFO)")
    
    args = parser.parse_args()
    
    # Set logging level
    logging.getLogger().setLevel(getattr(logging, args.log_level.upper()))
    
    # Create and start server
    server = StreamingServer(
        recv_host=args.recv_host,
        recv_port=args.recv_port,
        send_host=args.send_host,
        send_port=args.send_port,
        chunk_size=args.chunk_size
    )
    
    try:
        server.run()
    except KeyboardInterrupt:
        logger.info("Server stopped by user")

if __name__ == "__main__":
    main()