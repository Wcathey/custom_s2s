#!/usr/bin/env python3
"""
WebSocket Bridge Server for Speech-to-Speech Pipeline
Bridges WebSocket clients with the existing socket-based s2s_pipeline.py server
"""

import asyncio
import websockets
import socket
import logging
import json
import argparse
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class WebSocketBridge:
    def __init__(self, ws_host="0.0.0.0", ws_port=8080, 
                 s2s_send_host="localhost", s2s_send_port=12345,
                 s2s_recv_host="localhost", s2s_recv_port=12346):
        self.ws_host = ws_host
        self.ws_port = ws_port
        self.s2s_send_host = s2s_send_host
        self.s2s_send_port = s2s_send_port
        self.s2s_recv_host = s2s_recv_host
        self.s2s_recv_port = s2s_recv_port
        self.active_connections = set()
        
    async def handle_websocket(self, websocket, path):
        """Handle WebSocket client connections"""
        logger.info(f"New WebSocket connection from {websocket.remote_address}")
        self.active_connections.add(websocket)
        
        # Create socket connections to s2s_pipeline server
        send_socket = None
        recv_socket = None
        
        try:
            # Connect to s2s_pipeline server for sending audio
            send_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            send_socket.connect((self.s2s_send_host, self.s2s_send_port))
            logger.info(f"Connected to s2s_pipeline send port {self.s2s_send_port}")
            
            # Connect to s2s_pipeline server for receiving audio
            recv_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            recv_socket.connect((self.s2s_recv_host, self.s2s_recv_port))
            logger.info(f"Connected to s2s_pipeline recv port {self.s2s_recv_port}")
            
            # Send connection confirmation
            await websocket.send("Connected to speech-to-speech server")
            
            # Start tasks for bidirectional communication
            recv_task = asyncio.create_task(
                self.forward_from_s2s_to_websocket(recv_socket, websocket)
            )
            send_task = asyncio.create_task(
                self.forward_from_websocket_to_s2s(websocket, send_socket)
            )
            
            # Wait for either task to complete (usually means disconnection)
            done, pending = await asyncio.wait(
                [recv_task, send_task], 
                return_when=asyncio.FIRST_COMPLETED
            )
            
            # Cancel remaining tasks
            for task in pending:
                task.cancel()
                
        except ConnectionRefusedError:
            error_msg = f"Could not connect to s2s_pipeline server at {self.s2s_send_host}:{self.s2s_send_port}"
            logger.error(error_msg)
            try:
                await websocket.send(f"Error: {error_msg}")
            except:
                pass
                
        except Exception as e:
            logger.error(f"WebSocket handler error: {e}")
            
        finally:
            # Clean up connections
            self.active_connections.discard(websocket)
            if send_socket:
                send_socket.close()
            if recv_socket:
                recv_socket.close()
            logger.info(f"WebSocket connection closed for {websocket.remote_address}")
    
    async def forward_from_websocket_to_s2s(self, websocket, send_socket):
        """Forward audio data from WebSocket client to s2s_pipeline server"""
        try:
            async for message in websocket:
                if isinstance(message, bytes):
                    # Forward binary audio data to s2s_pipeline
                    send_socket.sendall(message)
                    logger.debug(f"Forwarded {len(message)} bytes to s2s_pipeline")
                else:
                    # Handle text messages (control messages)
                    logger.info(f"Received text message: {message}")
                    
        except websockets.exceptions.ConnectionClosed:
            logger.info("WebSocket client disconnected")
        except Exception as e:
            logger.error(f"Error forwarding to s2s_pipeline: {e}")
    
    async def forward_from_s2s_to_websocket(self, recv_socket, websocket):
        """Forward audio responses from s2s_pipeline server to WebSocket client"""
        try:
            recv_socket.settimeout(0.1)  # Non-blocking with short timeout
            
            while True:
                try:
                    # Receive audio data from s2s_pipeline
                    data = recv_socket.recv(4096)
                    if not data:
                        break
                        
                    # Forward to WebSocket client
                    await websocket.send(data)
                    logger.debug(f"Forwarded {len(data)} bytes to WebSocket client")
                    
                except socket.timeout:
                    # No data available, continue loop
                    await asyncio.sleep(0.01)
                    continue
                    
        except websockets.exceptions.ConnectionClosed:
            logger.info("WebSocket client disconnected during response forwarding")
        except Exception as e:
            logger.error(f"Error forwarding from s2s_pipeline: {e}")
    
    async def start_server(self):
        """Start the WebSocket bridge server"""
        logger.info(f"Starting WebSocket bridge server on {self.ws_host}:{self.ws_port}")
        logger.info(f"Bridging to s2s_pipeline at {self.s2s_send_host}:{self.s2s_send_port} (send) and {self.s2s_recv_host}:{self.s2s_recv_port} (recv)")
        
        async with websockets.serve(self.handle_websocket, self.ws_host, self.ws_port):
            logger.info("WebSocket bridge server is running...")
            await asyncio.Future()  # Run forever

def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="WebSocket Bridge for Speech-to-Speech Pipeline")
    parser.add_argument("--ws-host", default="0.0.0.0", help="WebSocket server host (default: 0.0.0.0)")
    parser.add_argument("--ws-port", type=int, default=8080, help="WebSocket server port (default: 8080)")
    parser.add_argument("--s2s-send-host", default="localhost", help="s2s_pipeline send host (default: localhost)")
    parser.add_argument("--s2s-send-port", type=int, default=12345, help="s2s_pipeline send port (default: 12345)")
    parser.add_argument("--s2s-recv-host", default="localhost", help="s2s_pipeline recv host (default: localhost)")
    parser.add_argument("--s2s-recv-port", type=int, default=12346, help="s2s_pipeline recv port (default: 12346)")
    parser.add_argument("--log-level", default="INFO", help="Logging level (default: INFO)")
    
    args = parser.parse_args()
    
    # Set logging level
    logging.getLogger().setLevel(getattr(logging, args.log_level.upper()))
    
    # Create and start bridge server
    bridge = WebSocketBridge(
        ws_host=args.ws_host,
        ws_port=args.ws_port,
        s2s_send_host=args.s2s_send_host,
        s2s_send_port=args.s2s_send_port,
        s2s_recv_host=args.s2s_recv_host,
        s2s_recv_port=args.s2s_recv_port
    )
    
    try:
        asyncio.run(bridge.start_server())
    except KeyboardInterrupt:
        logger.info("WebSocket bridge server stopped by user")

if __name__ == "__main__":
    main()