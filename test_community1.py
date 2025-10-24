"""
Real-time Speaker Diarization Test - Using community-1 Model
New pyannote.audio 4.0 with community-1 for better multilingual support
"""

import gradio as gr
from pathlib import Path
from datetime import datetime
import threading
import time
import json
import warnings

# Suppress torchcodec warnings
warnings.filterwarnings('ignore', category=UserWarning, message='.*torchcodec.*')
warnings.filterwarnings('ignore', category=UserWarning, message='.*std.*degrees of freedom.*')

# Check microphone support
MICROPHONE_AVAILABLE = False
try:
    import sounddevice as sd
    sd.query_devices()
    MICROPHONE_AVAILABLE = True
except:
    pass


class RealtimeApp:
    def __init__(self):
        self.is_running = False
        self.segments = []
        self.start_time = None
        self.error_message = None
        self.debug_log = []
        self.speaker_map = {}
        self.current_audio_file = None
        self.current_rttm_file = None
        self.audio_chunks = []
        self.sample_rate = 16000
        self.pipeline = None
        
    def format_time(self, seconds):
        mins = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{mins:02d}:{secs:02d}"
    
    def load_pipeline(self):
        """Load community-1 pipeline"""
        if self.pipeline is None:
            try:
                from pyannote.audio import Pipeline
                import torch
                self.debug_log.append("Loading community-1 model...")
                
                # Suppress torchcodec warnings (we'll use soundfile for audio loading)
                import warnings
                warnings.filterwarnings('ignore', message='.*torchcodec.*')
                
                # Load community-1 pipeline
                # Note: newer pyannote.audio uses 'token' instead of 'use_auth_token'
                try:
                    # Try new API first (pyannote.audio 3.0+)
                    self.pipeline = Pipeline.from_pretrained(
                        "pyannote/speaker-diarization-community-1"
                    )
                except TypeError:
                    # Fallback to old API
                    self.pipeline = Pipeline.from_pretrained(
                        "pyannote/speaker-diarization-community-1",
                        use_auth_token=True
                    )
                
                self.debug_log.append("✅ community-1 model loaded successfully!")
                self.debug_log.append("Features: Better speaker assignment, overlapped speech detection")
                self.debug_log.append("Note: Using soundfile for audio loading (torchcodec not required)")
                return True
            except Exception as e:
                import traceback
                error_msg = str(e)
                self.debug_log.append(f"❌ Failed to load community-1: {error_msg}")
                
                # Provide helpful hints based on error
                if "401" in error_msg or "authenticate" in error_msg.lower():
                    self.debug_log.append("Authentication Error:")
                    self.debug_log.append("1. Run: huggingface-cli login")
                    self.debug_log.append("2. Accept terms: https://huggingface.co/pyannote/speaker-diarization-community-1")
                elif "404" in error_msg or "not found" in error_msg.lower():
                    self.debug_log.append("Model Not Found:")
                    self.debug_log.append("1. Check internet connection")
                    self.debug_log.append("2. Accept terms: https://huggingface.co/pyannote/speaker-diarization-community-1")
                else:
                    self.debug_log.append("Error Details:")
                    self.debug_log.append(traceback.format_exc()[-500:])  # Last 500 chars
                
                return False
        return True
    
    def start_microphone(self, device_id, delta_new=0.8):
        if not MICROPHONE_AVAILABLE:
            return "❌ Microphone not available"
        
        if self.is_running:
            return "❌ Already running"
        
        # Load pipeline first
        if not self.load_pipeline():
            return "❌ Failed to load community-1 model. Check debug log below."
        
        self.is_running = True
        self.segments = []
        self.audio_chunks = []
        self.start_time = time.time()
        self.error_message = None
        self.debug_log.append(f"Starting microphone recording with community-1...")
        
        # Start recording thread
        threading.Thread(target=self._record_and_process, args=(device_id,), daemon=True).start()
        
        return f"🎤 **Recording started with community-1!**\n\n✨ **New features:**\n- Better speaker assignment\n- Improved overlapped speech detection\n- Better multilingual support (Thai included)\n\nSpeak now, then click **'🔄 Refresh Results'** to see detected speakers."
    
    def _record_and_process(self, device_id):
        """Record audio and process with community-1"""
        try:
            import sounddevice as sd
            import numpy as np
            import soundfile as sf
            
            self.debug_log.append("Starting audio recording...")
            
            # Record for up to 5 minutes
            duration = 300
            
            if device_id and device_id >= 0:
                recording = sd.rec(
                    int(duration * self.sample_rate),
                    samplerate=self.sample_rate,
                    channels=1,
                    device=device_id,
                    blocking=False
                )
            else:
                recording = sd.rec(
                    int(duration * self.sample_rate),
                    samplerate=self.sample_rate,
                    channels=1,
                    blocking=False
                )
            
            self.debug_log.append("Recording in progress... (max 5 minutes)")
            
            # Wait for user to stop
            while self.is_running:
                time.sleep(0.1)
            
            # Stop recording
            sd.stop()
            
            # Get recorded audio
            non_zero_indices = np.where(np.abs(recording) > 1e-6)[0]
            if len(non_zero_indices) > 0:
                last_sample = non_zero_indices[-1] + self.sample_rate
                audio_data = recording[:last_sample]
            else:
                audio_data = recording
            
            self.debug_log.append(f"Recording stopped: {len(audio_data) / self.sample_rate:.2f}s of audio")
            
            # Save temporary audio file
            output_dir = Path("./output")
            output_dir.mkdir(exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            audio_file = output_dir / f"mic_community1_{timestamp}.wav"
            
            sf.write(str(audio_file), audio_data, self.sample_rate)
            self.current_audio_file = str(audio_file)
            self.debug_log.append(f"Audio saved: {audio_file.name}")
            
            # Process with community-1
            self.debug_log.append("Processing with community-1 pipeline...")
            self.debug_log.append(f"Audio duration: {len(audio_data) / self.sample_rate:.2f}s")
            self.debug_log.append("This may take 10-60 seconds depending on audio length...")
            
            # Load audio using soundfile (more reliable than torchcodec)
            import torch
            audio_tensor = torch.from_numpy(audio_data.squeeze()).float()
            audio_input = {
                "waveform": audio_tensor.unsqueeze(0),  # Add channel dimension
                "sample_rate": self.sample_rate
            }
            
            self.debug_log.append("Running diarization model...")
            try:
                diarization = self.pipeline(audio_input)
                self.debug_log.append(f"Diarization complete! Type: {type(diarization).__name__}")
            except Exception as e:
                import traceback
                self.debug_log.append(f"❌ Diarization failed: {e}")
                self.debug_log.append(traceback.format_exc())
                raise
            
            # Convert to segments
            # community-1 returns DiarizeOutput object
            try:
                self.debug_log.append(f"Extracting segments from {type(diarization).__name__}")
                
                # DiarizeOutput has speaker_diarization attribute (Annotation object)
                if hasattr(diarization, 'speaker_diarization'):
                    self.debug_log.append("Using .speaker_diarization attribute")
                    annotation = diarization.speaker_diarization
                    for segment, _, speaker in annotation.itertracks(yield_label=True):
                        self.segments.append({
                            'start': segment.start,
                            'end': segment.end,
                            'speaker': speaker,
                            'elapsed': segment.start
                        })
                # Fallback: diarization attribute (older versions)
                elif hasattr(diarization, 'diarization'):
                    self.debug_log.append("Using .diarization attribute")
                    annotation = diarization.diarization
                    for segment, _, speaker in annotation.itertracks(yield_label=True):
                        self.segments.append({
                            'start': segment.start,
                            'end': segment.end,
                            'speaker': speaker,
                            'elapsed': segment.start
                        })
                # Try segments attribute
                elif hasattr(diarization, 'segments'):
                    self.debug_log.append("Using .segments attribute")
                    for segment in diarization.segments:
                        self.segments.append({
                            'start': segment.start,
                            'end': segment.end,
                            'speaker': segment.speaker,
                            'elapsed': segment.start
                        })
                # Try old API (pyannote 3.x Annotation object)
                elif hasattr(diarization, 'itertracks'):
                    self.debug_log.append("Using .itertracks() directly")
                    for turn, _, speaker in diarization.itertracks(yield_label=True):
                        self.segments.append({
                            'start': turn.start,
                            'end': turn.end,
                            'speaker': speaker,
                            'elapsed': turn.start
                        })
                else:
                    self.debug_log.append(f"Unknown format. Attributes: {[a for a in dir(diarization) if not a.startswith('_')]}")
                    
            except Exception as e:
                import traceback
                self.debug_log.append(f"⚠️ Segment parsing error: {e}")
                self.debug_log.append(f"Traceback: {traceback.format_exc()}")
            
            self.debug_log.append(f"✅ Processing complete: {len(self.segments)} segments detected")
            
            # Save RTTM
            rttm_file = output_dir / f"mic_community1_{timestamp}.rttm"
            try:
                self.debug_log.append(f"Attempting to save RTTM to {rttm_file}")
                self.debug_log.append(f"Diarization type: {type(diarization)}")
                self.debug_log.append(f"Has to_rttm: {hasattr(diarization, 'to_rttm')}")
                self.debug_log.append(f"Has write_rttm: {hasattr(diarization, 'write_rttm')}")
                
                # DiarizeOutput has speaker_diarization attribute (Annotation object)
                if hasattr(diarization, 'speaker_diarization'):
                    self.debug_log.append("Using .speaker_diarization.write_rttm() method")
                    with open(rttm_file, 'w') as f:
                        diarization.speaker_diarization.write_rttm(f)
                # DiarizeOutput has to_rttm() method
                elif hasattr(diarization, 'to_rttm'):
                    self.debug_log.append("Using to_rttm() method")
                    rttm_content = diarization.to_rttm(uri=str(audio_file))
                    with open(rttm_file, 'w') as f:
                        f.write(rttm_content)
                # DiarizeOutput has diarization attribute (Annotation object)
                elif hasattr(diarization, 'diarization'):
                    self.debug_log.append("Using .diarization.write_rttm() method")
                    with open(rttm_file, 'w') as f:
                        diarization.diarization.write_rttm(f)
                # Try old API
                elif hasattr(diarization, 'write_rttm'):
                    self.debug_log.append("Using write_rttm() method")
                    with open(rttm_file, 'w') as f:
                        diarization.write_rttm(f)
                else:
                    # Manual RTTM creation
                    self.debug_log.append(f"Manual RTTM creation from {len(self.segments)} segments")
                    with open(rttm_file, 'w') as f:
                        for seg in self.segments:
                            line = f"SPEAKER mic 1 {seg['start']:.3f} {seg['end']-seg['start']:.3f} <NA> <NA> {seg['speaker']} <NA> <NA>\n"
                            f.write(line)
                
                # Verify file was created
                if rttm_file.exists():
                    self.current_rttm_file = str(rttm_file)
                    file_size = rttm_file.stat().st_size
                    self.debug_log.append(f"✅ RTTM saved: {rttm_file.name} ({file_size} bytes)")
                else:
                    self.debug_log.append(f"⚠️ RTTM file was not created!")
                    
            except Exception as e:
                import traceback
                self.debug_log.append(f"❌ RTTM save error: {e}")
                self.debug_log.append(traceback.format_exc())
            
        except Exception as e:
            self.error_message = str(e)
            import traceback
            self.debug_log.append(f"ERROR: {e}")
            self.debug_log.append(traceback.format_exc())
        finally:
            self.is_running = False
    
    def stop_microphone(self):
        self.is_running = False
        time.sleep(0.5)
        return "⏹️ **Stopped** - Processing audio with community-1..."
    
    def get_export_files(self):
        """Return file paths only if they exist"""
        import os
        rttm = self.current_rttm_file if self.current_rttm_file and os.path.exists(self.current_rttm_file) else None
        audio = self.current_audio_file if self.current_audio_file and os.path.exists(self.current_audio_file) else None
        return rttm, audio
    
    def process_file(self, audio_file):
        """Process uploaded audio file with community-1"""
        if audio_file is None:
            return "❌ No file uploaded", "", "", None, None
        
        try:
            import shutil
            
            # Load pipeline
            if not self.load_pipeline():
                return "❌ Failed to load community-1 model. Check debug log.", "", "", None, None
            
            # Reset state
            self.segments = []
            self.start_time = time.time()
            self.error_message = None
            self.debug_log = ["Processing uploaded file with community-1..."]
            
            # Save uploaded file
            output_dir = Path("./output")
            output_dir.mkdir(exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            audio_path = output_dir / f"upload_community1_{timestamp}.wav"
            shutil.copy(audio_file, audio_path)
            self.current_audio_file = str(audio_path)
            
            self.debug_log.append(f"File saved: {audio_path.name}")
            
            # Process with community-1
            self.debug_log.append("Processing with community-1 pipeline...")
            
            # Load audio using soundfile (avoids torchcodec issues)
            import soundfile as sf
            import torch
            audio_data, sr = sf.read(str(audio_path))
            
            # Convert to tensor
            if len(audio_data.shape) == 1:
                audio_data = audio_data.reshape(-1, 1)  # Make it (samples, channels)
            
            audio_tensor = torch.from_numpy(audio_data.T).float()  # Transpose to (channels, samples)
            audio_input = {
                "waveform": audio_tensor,
                "sample_rate": sr
            }
            
            diarization = self.pipeline(audio_input)
            
            # Convert to segments
            # Handle both old and new API formats
            try:
                self.debug_log.append(f"Extracting segments from {type(diarization).__name__}")
                
                # DiarizeOutput has speaker_diarization attribute
                if hasattr(diarization, 'speaker_diarization'):
                    self.debug_log.append("Using .speaker_diarization attribute")
                    annotation = diarization.speaker_diarization
                    for segment, _, speaker in annotation.itertracks(yield_label=True):
                        self.segments.append({
                            'start': segment.start,
                            'end': segment.end,
                            'speaker': speaker,
                            'elapsed': time.time() - self.start_time
                        })
                # Fallback: diarization attribute
                elif hasattr(diarization, 'diarization'):
                    self.debug_log.append("Using .diarization attribute")
                    annotation = diarization.diarization
                    for segment, _, speaker in annotation.itertracks(yield_label=True):
                        self.segments.append({
                            'start': segment.start,
                            'end': segment.end,
                            'speaker': speaker,
                            'elapsed': time.time() - self.start_time
                        })
                # Try segments attribute
                elif hasattr(diarization, 'segments'):
                    self.debug_log.append("Using .segments attribute")
                    for segment in diarization.segments:
                        self.segments.append({
                            'start': segment.start,
                            'end': segment.end,
                            'speaker': segment.speaker,
                            'elapsed': time.time() - self.start_time
                        })
                # Try old API (Annotation object)
                elif hasattr(diarization, 'itertracks'):
                    self.debug_log.append("Using .itertracks() directly")
                    for turn, _, speaker in diarization.itertracks(yield_label=True):
                        self.segments.append({
                            'start': turn.start,
                            'end': turn.end,
                            'speaker': speaker,
                            'elapsed': time.time() - self.start_time
                        })
                else:
                    self.debug_log.append(f"Unknown format. Attributes: {[a for a in dir(diarization) if not a.startswith('_')]}")
                    
            except Exception as e:
                import traceback
                self.debug_log.append(f"⚠️ Segment parsing error: {e}")
                self.debug_log.append(f"Traceback: {traceback.format_exc()}")
            
            self.debug_log.append(f"✅ Processing complete: {len(self.segments)} segments detected")
            
            # Save RTTM
            output_file = output_dir / f"upload_community1_{timestamp}.rttm"
            try:
                self.debug_log.append(f"Attempting to save RTTM to {output_file}")
                
                # DiarizeOutput has speaker_diarization attribute
                if hasattr(diarization, 'speaker_diarization'):
                    self.debug_log.append("Using .speaker_diarization.write_rttm() method")
                    with open(output_file, 'w') as f:
                        diarization.speaker_diarization.write_rttm(f)
                # DiarizeOutput has to_rttm() method
                elif hasattr(diarization, 'to_rttm'):
                    self.debug_log.append("Using to_rttm() method")
                    rttm_content = diarization.to_rttm(uri=str(audio_path))
                    with open(output_file, 'w') as f:
                        f.write(rttm_content)
                # DiarizeOutput has diarization attribute
                elif hasattr(diarization, 'diarization'):
                    self.debug_log.append("Using .diarization.write_rttm() method")
                    with open(output_file, 'w') as f:
                        diarization.diarization.write_rttm(f)
                # Try old API
                elif hasattr(diarization, 'write_rttm'):
                    self.debug_log.append("Using write_rttm() method")
                    with open(output_file, 'w') as f:
                        diarization.write_rttm(f)
                else:
                    # Manual RTTM creation
                    self.debug_log.append(f"Manual RTTM creation from {len(self.segments)} segments")
                    with open(output_file, 'w') as f:
                        for seg in self.segments:
                            line = f"SPEAKER upload 1 {seg['start']:.3f} {seg['end']-seg['start']:.3f} <NA> <NA> {seg['speaker']} <NA> <NA>\n"
                            f.write(line)
                
                # Verify file was created
                if output_file.exists():
                    self.current_rttm_file = str(output_file)
                    file_size = output_file.stat().st_size
                    self.debug_log.append(f"✅ RTTM saved: {output_file.name} ({file_size} bytes)")
                else:
                    self.debug_log.append(f"⚠️ RTTM file was not created!")
                    
            except Exception as e:
                import traceback
                self.debug_log.append(f"❌ RTTM save error: {e}")
                self.debug_log.append(traceback.format_exc())
            
            self.debug_log.append("✅ Complete!")
            
            return (
                self.get_status(),
                self.get_visualization(),
                self.get_metrics(),
                self.current_rttm_file,
                self.current_audio_file
            )
            
        except Exception as e:
            self.error_message = str(e)
            import traceback
            self.debug_log.append(f"ERROR: {e}")
            self.debug_log.append(traceback.format_exc())
            return f"❌ Error: {e}", "", "", None, None
    
    def get_status(self):
        debug_info = ""
        if self.debug_log:
            debug_info = "\n\n### 🔍 Debug Log\n```\n" + "\n".join(self.debug_log[-10:]) + "\n```\n"
        
        if self.error_message:
            return f"❌ **ERROR**\n\n{self.error_message}{debug_info}"
        
        if not self.is_running and not self.segments and not self.debug_log:
            return "**Status:** Ready to start with community-1\n\nClick 'Start' button to begin recording."
        
        if self.is_running:
            elapsed = time.time() - self.start_time if self.start_time else 0
            status = f"🎤 **RECORDING IN PROGRESS** - Elapsed: {self.format_time(elapsed)}\n\n"
            status += f"_Click 'Stop' to finish recording and process with community-1_\n\n"
        else:
            elapsed = time.time() - self.start_time if self.start_time else 0
            status = f"⏹️ **STOPPED** - Total Duration: {self.format_time(elapsed)}\n\n"
        
        if not self.segments:
            status += "**Processing or waiting for speech...**\n\n"
            status += "_Click 'Refresh Results' to see updates._"
            status += debug_info
            return status
        
        speakers = set(s['speaker'] for s in self.segments)
        status += f"## 🎤 **Detected Speakers: {len(speakers)}** (community-1)\n\n"
        status += f"**Total Segments: {len(self.segments)}**\n\n"
        
        status += "### 📊 Recent Segments\n\n"
        status += "| Time | Speaker | Duration |\n"
        status += "|------|---------|----------|\n"
        
        recent = self.segments[-10:]
        for seg in recent:
            start = self.format_time(seg['start'])
            duration = seg['end'] - seg['start']
            status += f"| {start} | {seg['speaker']} | {duration:.1f}s |\n"
        
        if len(self.segments) > 10:
            status += f"\n*...and {len(self.segments) - 10} more segments*\n"
        
        status += debug_info
        return status
    
    def get_visualization(self):
        if not self.segments:
            return ""
        
        speakers = sorted(set(s['speaker'] for s in self.segments))
        max_time = max(s['end'] for s in self.segments)
        timeline_width = 60
        
        viz = "### 🎨 Speaker Timeline (community-1)\n\n```\n"
        
        for speaker in speakers:
            viz += f"{speaker:<12} |"
            timeline = [' '] * timeline_width
            speaker_segs = [s for s in self.segments if s['speaker'] == speaker]
            
            for seg in speaker_segs:
                start_pos = int((seg['start'] / max_time) * timeline_width)
                end_pos = int((seg['end'] / max_time) * timeline_width)
                end_pos = max(start_pos + 1, end_pos)
                for i in range(start_pos, min(end_pos, timeline_width)):
                    timeline[i] = '█'
            
            viz += ''.join(timeline) + "|\n"
        
        viz += f"\n{'0:00':<12} |{'─' * timeline_width}| {self.format_time(max_time)}\n"
        viz += "```\n"
        
        return viz
    
    def get_metrics(self):
        if not self.segments:
            return ""
        
        elapsed = time.time() - self.start_time if self.start_time else 0
        speakers = set(s['speaker'] for s in self.segments)
        max_time = max(s['end'] for s in self.segments) if self.segments else 0
        
        metrics = "### 📈 Metrics (community-1)\n\n"
        metrics += f"- **Model:** pyannote/speaker-diarization-community-1\n"
        metrics += f"- **Speakers:** {len(speakers)}\n"
        metrics += f"- **Segments:** {len(self.segments)}\n"
        metrics += f"- **Audio Duration:** {self.format_time(max_time)}\n"
        metrics += f"- **Processing Time:** {self.format_time(elapsed)}\n"
        
        # Check for overlapped speech
        overlaps = 0
        for i, seg1 in enumerate(self.segments):
            for seg2 in self.segments[i+1:]:
                if seg1['speaker'] != seg2['speaker']:
                    if seg1['start'] < seg2['end'] and seg2['start'] < seg1['end']:
                        overlaps += 1
        
        if overlaps > 0:
            metrics += f"- **Overlapped Speech:** {overlaps} instances detected ✨\n"
        
        return metrics


app = RealtimeApp()

# Create interface
with gr.Blocks(title="Real-time Diarization - community-1", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 🎙️ Real-time Speaker Diarization - community-1 Model
    
    **Using pyannote.audio 4.0 with community-1 for better multilingual support!**
    
    ### ✨ New Features:
    - Better speaker assignment and counting
    - Improved overlapped speech detection
    - Better multilingual support (works great with Thai! 🇹🇭)
    - Based on latest pyannote.audio 4.0
    """)
    
    if MICROPHONE_AVAILABLE:
        with gr.Tabs():
            # Microphone Tab
            with gr.Tab("🎤 Microphone (Live)"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### 🎤 Controls")
                
                        try:
                            devices = sd.query_devices()
                            choices = [("Default", -1)]
                            for i, dev in enumerate(devices):
                                if dev['max_input_channels'] > 0:
                                    choices.append((f"{i}: {dev['name'][:30]}", i))
                        except:
                            choices = [("Default", -1)]
                        
                        device = gr.Dropdown(choices=choices, value=-1, label="Microphone")
                        
                        with gr.Row():
                            start_btn = gr.Button("▶️ Start", variant="primary", size="lg")
                            stop_btn = gr.Button("⏹️ Stop", variant="stop", size="lg")
                        
                        refresh_btn = gr.Button("🔄 Refresh Results", variant="secondary", size="lg")
                        
                        gr.Markdown("""
                        ### 💡 Instructions
                        1. Click **▶️ Start** to record
                        2. **Speak normally** (works with Thai!)
                        3. Click **⏹️ Stop** when done
                        4. Click **🔄 Refresh** to see results
                        
                        **Tips:**
                        - 5+ seconds per person recommended
                        - Works with any language including Thai
                        - Detects overlapped speech
                        """)
                        
                        gr.Markdown("### 📥 Export Results")
                        export_rttm_btn = gr.File(label="Download RTTM", value=None, interactive=False)
                        export_audio_btn = gr.File(label="Download Audio", value=None, interactive=False)
                    
                    with gr.Column(scale=2):
                        gr.Markdown("### 📊 Live Results")
                        mic_status_md = gr.Markdown("Click 'Start' to begin with community-1")
                        mic_viz_md = gr.Markdown("")
                        mic_metrics_md = gr.Markdown("")
        
                def start_and_refresh(device_id):
                    app.current_rttm_file = None
                    app.current_audio_file = None
                    msg = app.start_microphone(device_id, delta_new=0.8)
                    return (msg, "", "", None, None)
                
                def stop_and_refresh():
                    msg = app.stop_microphone()
                    # Wait a bit for processing
                    time.sleep(1)
                    rttm, audio = app.get_export_files()
                    return (
                        app.get_status(),
                        app.get_visualization(),
                        app.get_metrics(),
                        rttm,
                        audio
                    )
                
                def refresh_only():
                    rttm, audio = app.get_export_files()
                    return (
                        app.get_status(),
                        app.get_visualization(),
                        app.get_metrics(),
                        rttm,
                        audio
                    )
                
                start_btn.click(
                    fn=start_and_refresh,
                    inputs=[device],
                    outputs=[mic_status_md, mic_viz_md, mic_metrics_md, export_rttm_btn, export_audio_btn]
                )
                
                stop_btn.click(
                    fn=stop_and_refresh,
                    outputs=[mic_status_md, mic_viz_md, mic_metrics_md, export_rttm_btn, export_audio_btn]
                )
                
                refresh_btn.click(
                    fn=refresh_only,
                    outputs=[mic_status_md, mic_viz_md, mic_metrics_md, export_rttm_btn, export_audio_btn]
                )
            
            # File Upload Tab
            with gr.Tab("📁 Upload Audio File"):
                gr.Markdown("""
                ### Upload Audio File for Speaker Diarization with community-1
                Upload an audio file to identify and separate speakers using the latest community-1 model.
                **Perfect for testing Thai language diarization!** 🇹🇭
                """)
                
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### 📤 Upload")
                        file_input = gr.Audio(type="filepath", label="Audio File")
                        process_btn = gr.Button("🎯 Process File", variant="primary", size="lg")
                        
                        gr.Markdown("""
                        ### 💡 Instructions
                        1. Upload audio file (WAV/MP3)
                        2. Click **🎯 Process File**
                        3. Wait for community-1 processing
                        4. Download results
                        
                        **Supported:** WAV, MP3, FLAC, OGG
                        **Languages:** All (including Thai)
                        """)
                        
                        gr.Markdown("### 📥 Export Results")
                        file_rttm_export = gr.File(label="Download RTTM")
                        file_audio_export = gr.File(label="Download Audio")
                    
                    with gr.Column(scale=2):
                        gr.Markdown("### 📊 Results")
                        file_status_md = gr.Markdown("Upload a file to begin")
                        file_viz_md = gr.Markdown("")
                        file_metrics_md = gr.Markdown("")
                
                process_btn.click(
                    fn=app.process_file,
                    inputs=[file_input],
                    outputs=[file_status_md, file_viz_md, file_metrics_md, file_rttm_export, file_audio_export]
                )
    
    else:
        gr.Markdown("❌ **Microphone not available.** Install PortAudio to enable.")
    
    gr.Markdown("""
    ---
    ### 🔬 About community-1
    
    The **community-1** model is the latest open-source speaker diarization model from pyannote.audio 4.0:
    
    - ✅ **Better speaker assignment** - Reduced speaker confusion
    - ✅ **Overlapped speech detection** - Identifies when multiple people speak simultaneously
    - ✅ **Multilingual support** - Works with any language including Thai
    - ✅ **Faster training** - 15x speed-up for custom fine-tuning
    
    #### 🇹🇭 Thai Language Support
    
    community-1 is language-agnostic and works well with Thai! You can also **fine-tune** it on Thai datasets:
    
    1. Prepare Thai audio dataset with speaker labels
    2. Use pyannote.audio 4.0 training pipeline
    3. Fine-tune segmentation and embedding models
    4. See: https://github.com/pyannote/pyannote-audio
    
    **Model Info:** https://huggingface.co/pyannote/speaker-diarization-community-1
    """)


if __name__ == "__main__":
    print("""
    ╔════════════════════════════════════════════════╗
    ║  Real-time Diarization - community-1           ║
    ║  Better multilingual support (Thai included!)  ║
    ╚════════════════════════════════════════════════╝
    """)
    
    demo.launch(
        server_name="0.0.0.0",
        server_port=None,
        inbrowser=True,
        share=False
    )
