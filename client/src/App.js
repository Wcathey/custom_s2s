import React, { useState, useRef, useEffect, useCallback } from 'react';
import './index.css';

const App = () => {
  const [isConnected, setIsConnected] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [serverHost, setServerHost] = useState('localhost');
  const [serverPort, setServerPort] = useState('12345');
  const [logs, setLogs] = useState([]);
  
  const wsRef = useRef(null);
  const mediaRecorderRef = useRef(null);
  const audioContextRef = useRef(null);
  const audioChunksRef = useRef([]);

  const addLog = useCallback((message, type = 'info') => {
    const timestamp = new Date().toLocaleTimeString();
    setLogs(prev => [...prev.slice(-50), { message, type, timestamp }]);
  }, []);

  const connectToServer = useCallback(() => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      addLog('Already connected to server', 'info');
      return;
    }

    try {
      const wsUrl = `ws://${serverHost}:${serverPort}`;
      addLog(`Connecting to ${wsUrl}...`, 'info');
      
      wsRef.current = new WebSocket(wsUrl);
      
      wsRef.current.onopen = () => {
        setIsConnected(true);
        addLog('Connected to server successfully', 'success');
      };
      
      wsRef.current.onmessage = (event) => {
        if (event.data instanceof Blob) {
          // Handle audio response
          addLog('Received audio response from server', 'success');
          playAudioBlob(event.data);
        } else {
          // Handle text message
          addLog(`Server message: ${event.data}`, 'info');
        }
      };
      
      wsRef.current.onclose = () => {
        setIsConnected(false);
        setIsRecording(false);
        addLog('Disconnected from server', 'error');
      };
      
      wsRef.current.onerror = (error) => {
        addLog(`WebSocket error: ${error.message || 'Connection failed'}`, 'error');
      };
      
    } catch (error) {
      addLog(`Connection error: ${error.message}`, 'error');
    }
  }, [serverHost, serverPort, addLog]);

  const disconnect = useCallback(() => {
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    setIsConnected(false);
    setIsRecording(false);
    addLog('Disconnected from server', 'info');
  }, [addLog]);

  const playAudioBlob = useCallback(async (blob) => {
    try {
      const audioUrl = URL.createObjectURL(blob);
      const audio = new Audio(audioUrl);
      
      audio.onended = () => {
        URL.revokeObjectURL(audioUrl);
      };
      
      await audio.play();
      addLog('Playing audio response', 'success');
    } catch (error) {
      addLog(`Audio playback error: ${error.message}`, 'error');
    }
  }, [addLog]);

  const startRecording = useCallback(async () => {
    if (!isConnected) {
      addLog('Not connected to server', 'error');
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ 
        audio: {
          sampleRate: 16000,
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true
        } 
      });
      
      audioContextRef.current = new (window.AudioContext || window.webkitAudioContext)({
        sampleRate: 16000
      });
      
      mediaRecorderRef.current = new MediaRecorder(stream, {
        mimeType: 'audio/webm;codecs=opus'
      });
      
      audioChunksRef.current = [];
      
      mediaRecorderRef.current.ondataavailable = (event) => {
        if (event.data.size > 0) {
          audioChunksRef.current.push(event.data);
        }
      };
      
      mediaRecorderRef.current.onstop = () => {
        const audioBlob = new Blob(audioChunksRef.current, { type: 'audio/webm' });
        if (wsRef.current?.readyState === WebSocket.OPEN) {
          wsRef.current.send(audioBlob);
          addLog(`Sent audio chunk (${audioBlob.size} bytes)`, 'info');
        }
        audioChunksRef.current = [];
      };
      
      mediaRecorderRef.current.start();
      setIsRecording(true);
      addLog('Started recording audio', 'success');
      
    } catch (error) {
      addLog(`Recording error: ${error.message}`, 'error');
    }
  }, [isConnected, addLog]);

  const stopRecording = useCallback(() => {
    if (mediaRecorderRef.current && isRecording) {
      mediaRecorderRef.current.stop();
      mediaRecorderRef.current.stream.getTracks().forEach(track => track.stop());
      setIsRecording(false);
      addLog('Stopped recording audio', 'info');
    }
  }, [isRecording, addLog]);

  const clearLogs = useCallback(() => {
    setLogs([]);
  }, []);

  useEffect(() => {
    return () => {
      if (wsRef.current) {
        wsRef.current.close();
      }
      if (mediaRecorderRef.current && isRecording) {
        mediaRecorderRef.current.stop();
        mediaRecorderRef.current.stream.getTracks().forEach(track => track.stop());
      }
    };
  }, [isRecording]);

  return (
    <div className="app">
      <div className="container">
        <h1 className="title">Speech-to-Speech Client</h1>
        
        <div className={`status ${isConnected ? 'connected' : 'disconnected'}`}>
          {isConnected ? '🟢 Connected' : '🔴 Disconnected'}
        </div>

        <div className="input-group">
          <label htmlFor="host">Server Host:</label>
          <input
            id="host"
            type="text"
            value={serverHost}
            onChange={(e) => setServerHost(e.target.value)}
            disabled={isConnected}
            placeholder="localhost"
          />
        </div>

        <div className="input-group">
          <label htmlFor="port">Server Port:</label>
          <input
            id="port"
            type="text"
            value={serverPort}
            onChange={(e) => setServerPort(e.target.value)}
            disabled={isConnected}
            placeholder="12345"
          />
        </div>

        <div className="controls">
          {!isConnected ? (
            <button className="btn primary" onClick={connectToServer}>
              Connect to Server
            </button>
          ) : (
            <button className="btn danger" onClick={disconnect}>
              Disconnect
            </button>
          )}
          
          {isConnected && !isRecording && (
            <button className="btn success" onClick={startRecording}>
              🎤 Start Recording
            </button>
          )}
          
          {isRecording && (
            <button className="btn danger" onClick={stopRecording}>
              ⏹️ Stop Recording
            </button>
          )}
          
          <button className="btn primary" onClick={clearLogs}>
            Clear Logs
          </button>
        </div>

        {logs.length > 0 && (
          <div className="logs">
            <h3>Connection Logs</h3>
            <div className="log-container">
              {logs.map((log, index) => (
                <div key={index} className={`log-entry ${log.type}`}>
                  <span style={{ opacity: 0.7 }}>[{log.timestamp}]</span> {log.message}
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};

export default App;