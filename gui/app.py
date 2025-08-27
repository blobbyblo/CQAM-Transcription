import os
import sys
import json
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext
import logging
import pygame

# Ensure the project root is on sys.path for module imports.
project_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_path not in sys.path:
    sys.path.insert(0, project_path)

# Import project modules.
from utils.audio_utils import AudioUtils
from diarization.diarize import DiarizeModule
from transcription.whisper import WhisperModule

# Global variable for current pipeline step.
current_pipeline_step = "Idle"
# Global list to store segment info for transcript highlighting.
segments_info = []  # Each element: dict with keys: "start", "end", "tag"

# ---------------------------
# Utility: Format Time
# ---------------------------
def format_time(seconds):
    """Return a formatted time string.
    If seconds >= 60, return MM:SS, otherwise SS:MsMs."""
    seconds = float(seconds)
    if seconds >= 60:
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{minutes:02d}:{secs:02d}"
    else:
        return f"{seconds:05.2f}"

# ---------------------------
# Custom Logging Handler
# ---------------------------
class GuiLogHandler(logging.Handler):
    def __init__(self, progress_label, max_length=60):
        super().__init__()
        self.progress_label = progress_label
        self.max_length = max_length

    def emit(self, record):
        try:
            msg = record.getMessage()
            if len(msg) > self.max_length:
                msg = msg[:self.max_length] + "..."
            final_message = f"{current_pipeline_step} | {msg}"
            self.progress_label.after(0, lambda: self.progress_label.config(text=final_message))
        except Exception:
            self.handleError(record)

def update_progress(label, step_message):
    global current_pipeline_step
    current_pipeline_step = step_message
    label.after(0, lambda: label.config(text=current_pipeline_step))

# ---------------------------
# Audio Player Class with Manual Time Tracking and Slider Adjustment
# ---------------------------
class AudioPlayer:
    def __init__(self, audio_file, timeline_scale, play_button, volume_slider, transcript_widget, current_time_label, duration_label):
        pygame.mixer.init()
        self.audio_file = audio_file
        try:
            pygame.mixer.music.load(audio_file)
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load audio file: {e}")
            return
        self.timeline_scale = timeline_scale
        self.play_button = play_button
        self.volume_slider = volume_slider
        self.transcript_widget = transcript_widget
        self.current_time_label = current_time_label
        self.duration_label = duration_label

        # Manual time-tracking variables.
        self.last_seek_position = 0.0  # Last set position in seconds.
        self.resume_time = None  # Time at which playback resumed.
        self.playing = False
        self.started = False  # Has playback ever been started?
        self.current_segment_index = None  # Currently highlighted segment index.

        # Get audio duration.
        try:
            sound = pygame.mixer.Sound(audio_file)
            self.duration = sound.get_length()
        except Exception:
            self.duration = 0.0
        self.timeline_scale.config(to=self.duration)
        self.duration_label.config(text=format_time(self.duration))
        self.update_interval = 200  # ms
        self._update_loop()

    def get_current_position(self):
        if self.playing and self.resume_time is not None:
            return self.last_seek_position + (time.time() - self.resume_time)
        else:
            return self.last_seek_position

    def toggle_play_pause(self):
        if self.playing:
            self.pause()
        else:
            # When resuming, start from last_seek_position.
            if not self.started:
                pygame.mixer.music.play(start=self.last_seek_position)
                self.resume_time = time.time()
                self.started = True
            else:
                pygame.mixer.music.unpause()
                self.resume_time = time.time()
            self.play_button.config(text="Pause")
            self.playing = True

    def pause(self):
        if self.playing:
            pygame.mixer.music.pause()
            self.last_seek_position = self.get_current_position()
            self.resume_time = None
            self.play_button.config(text="Resume")
            self.playing = False

    def set_position(self, pos):
        """When the slider is adjusted, instantly pause and set the playback position."""
        pos = float(pos)
        # Immediately pause if playing.
        if self.playing:
            self.pause()
        # Restart playback at the new position to update pygame's internal position, then pause.
        pygame.mixer.music.play(start=pos)
        pygame.mixer.music.pause()
        self.last_seek_position = pos
        self.timeline_scale.set(pos)
        self.current_time_label.config(text=format_time(pos))

    def set_volume(self, val):
        vol = float(val) / 100.0
        pygame.mixer.music.set_volume(vol)

    def _update_loop(self):
        pos = self.get_current_position()
        self.timeline_scale.set(pos)
        self.current_time_label.config(text=format_time(pos))
        self._highlight_current_segment(pos)
        self.timeline_scale.after(self.update_interval, self._update_loop)

    def _highlight_current_segment(self, current_time):
        # Find the segment that covers current_time.
        idx = None
        for i, seg in enumerate(segments_info):
            if seg["start"] <= current_time < seg["end"]:
                idx = i
                break
        if idx is None and segments_info and current_time < segments_info[0]["end"]:
            idx = 0
        if idx is None and segments_info and current_time >= segments_info[-1]["end"]:
            idx = len(segments_info) - 1
        for seg in segments_info:
            self.transcript_widget.tag_config(seg["tag"], background="white")
        if idx is not None:
            self.transcript_widget.tag_config(segments_info[idx]["tag"], background="yellow")
            self.current_segment_index = idx

# ---------------------------
# Pipeline Functions
# ---------------------------
def run_pipeline(source_file, output_folder, transcript_widget, progress_label, skip_preprocessing):

    global segments_info
    segments_info = []  # Reset segment info.

    try:

        # Preprocessing Step
        if skip_preprocessing:
            update_progress(progress_label, "Skipping preprocessing, using original audio...")
            processed_audio = source_file
        else:
            update_progress(progress_label, "Preprocessing audio...")
            audio_util = AudioUtils()
            processed_audio = audio_util.process_audio(source_file, output_folder)

        # Check if Transcription Already Exists
        base_name = os.path.splitext(os.path.basename(processed_audio))[0]
        transcription_path = os.path.join(output_folder, f"{base_name}_transcription.json")
        if os.path.exists(transcription_path):
            if not messagebox.askyesno("Override Confirmation",
                                       f"Transcription file '{base_name}_transcription.json' already exists.\nOverride?"):
                update_progress(progress_label, "Pipeline aborted.")
                return
            
        # Diarization Step
        update_progress(progress_label, "Running diarization...")
        diarizer = DiarizeModule()
        diarization_segments = diarizer.diarize(processed_audio)
        diarization_json = os.path.join(output_folder, f"{base_name}_diarization.json")
        diarizer.save_json(diarization_segments, diarization_json)

        # Transcription Step
        update_progress(progress_label, "Transcribing audio...")
        whisper_module = WhisperModule()
        transcription = whisper_module.transcribe(processed_audio)
        if os.path.exists(diarization_json):
            with open(diarization_json, 'r') as f:
                diarization_data = json.load(f)
            transcription = whisper_module.apply_diarization(transcription, diarization_data)
        whisper_module.save_json(transcription, transcription_path)
        update_progress(progress_label, "Formatting transcript...")

        # Format and display the transcript
        transcript_widget.delete("1.0", tk.END)
        segments_info = []
        prev_speaker = None
        for i, segment in enumerate(transcription.get("segments", [])):
            current_speaker = segment.get("speaker", "unknown")
            text = segment.get("text", "").strip()
            tag_name = f"segment_{i}"

            # If the speaker is different than the previous segment, include the label;
            # otherwise, indent with spaces equal to (len(speaker) + 2).
            if prev_speaker is None or current_speaker != prev_speaker:
                line = f"\n{current_speaker}: {text}"
            else:
                indent = " " * (len(current_speaker) + 2)
                line = f"\n{indent}{text}"

            start_index = transcript_widget.index(tk.END)
            transcript_widget.insert(tk.END, line)
            end_index = transcript_widget.index(tk.END)
            transcript_widget.tag_add(tag_name, start_index, end_index)
            segments_info.append({
                "start": segment.get("start", 0),
                "end": segment.get("end", 0),
                "tag": tag_name
            })
            prev_speaker = current_speaker

        # Remove the very first newline.
        content = transcript_widget.get("1.0", tk.END)
        if content.startswith("\n"):
            transcript_widget.delete("1.0", "1.1")

        # Pipeline Completed
        update_progress(progress_label, "Pipeline completed successfully!")
        messagebox.showinfo("Success", "Pipeline completed successfully!")

    except Exception as e:

        update_progress(progress_label, "Error occurred!")
        messagebox.showerror("Error", f"An error occurred: {e}")

def start_pipeline(source_file, output_folder, transcript_widget, progress_label, skip_preprocessing):

    # Check for Valid Inputs
    if not source_file or not output_folder:
        messagebox.showerror("Error", "Select both a source file and an output folder.")
        return
    
    # Start Pipeline in Separate Thread
    thread = threading.Thread(target=run_pipeline, args=(source_file, output_folder, transcript_widget, progress_label, skip_preprocessing))
    thread.start()

def load_transcription(source_file, output_folder, transcript_widget):
    global segments_info
    if not source_file or not output_folder:
        messagebox.showerror("Error", "Select both a source file and an output folder.")
        return
    base_name = os.path.splitext(os.path.basename(source_file))[0]
    transcription_path = os.path.join(output_folder, f"{base_name}_transcription.json")
    if not os.path.exists(transcription_path):
        messagebox.showwarning("Not Found", f"No transcription found for {base_name}.")
        return
    try:
        with open(transcription_path, 'r') as f:
            transcription = json.load(f)
        transcript_widget.delete("1.0", tk.END)
        segments_info = []
        prev_speaker = None
        for i, segment in enumerate(transcription.get("segments", [])):
            current_speaker = segment.get("speaker", "unknown")
            text = segment.get("text", "").strip()
            tag_name = f"segment_{i}"
            if prev_speaker is None or current_speaker != prev_speaker:
                line = f"\n{current_speaker}: {text}"
            else:
                indent = " " * (len(current_speaker) + 2)
                line = f"\n{indent}{text}"
            start_index = transcript_widget.index(tk.END)
            transcript_widget.insert(tk.END, line)
            end_index = transcript_widget.index(tk.END)
            transcript_widget.tag_add(tag_name, start_index, end_index)
            segments_info.append({
                "start": segment.get("start", 0),
                "end": segment.get("end", 0),
                "tag": tag_name
            })
            prev_speaker = current_speaker
        if transcript_widget.get("1.0", tk.END).startswith("\n"):
            transcript_widget.delete("1.0", "1.1")
    except Exception as e:
        messagebox.showerror("Error", f"Error loading transcription: {e}")

def select_file(entry):
    file_path = filedialog.askopenfilename(
        title="Select Audio File",
        filetypes=[("Audio Files", "*.wav *.mp3 *.flac"), ("All Files", "*.*")]
    )
    if file_path:
        entry.delete(0, tk.END)
        entry.insert(0, file_path)

def select_folder(entry):
    folder_path = filedialog.askdirectory(title="Select Output Folder")
    if folder_path:
        entry.delete(0, tk.END)
        entry.insert(0, folder_path)

# ---------------------------
# Main GUI Setup
# ---------------------------
def main():
    root = tk.Tk()
    root.title("Norman Police Call Transcription System")

    tk.Label(root, text="Source Audio File:").grid(row=0, column=0, sticky="w", padx=5, pady=5)
    file_entry = tk.Entry(root, width=50)
    file_entry.grid(row=0, column=1, padx=5, pady=5)
    tk.Button(root, text="Browse", command=lambda: select_file(file_entry)).grid(row=0, column=2, padx=5, pady=5)

    tk.Label(root, text="Output Folder:").grid(row=1, column=0, sticky="w", padx=5, pady=5)
    folder_entry = tk.Entry(root, width=50)
    folder_entry.grid(row=1, column=1, padx=5, pady=5)
    tk.Button(root, text="Browse", command=lambda: select_folder(folder_entry)).grid(row=1, column=2, padx=5, pady=5)

    # Checkbutton to skip preprocessing.
    skip_preprocessing_var = tk.BooleanVar(value=False)
    skip_check = tk.Checkbutton(root, text="Skip Preprocessing", variable=skip_preprocessing_var)
    skip_check.grid(row=2, column=0, sticky="w", padx=5, pady=5)

    progress_label = tk.Label(root, text="Idle", fg="blue", anchor="w", width=80)
    progress_label.grid(row=2, column=1, columnspan=2, pady=5, padx=5)

    gui_handler = GuiLogHandler(progress_label)
    gui_handler.setLevel(logging.INFO)
    formatter = logging.Formatter("%(message)s")
    gui_handler.setFormatter(formatter)
    logging.getLogger().addHandler(gui_handler)

    button_frame = tk.Frame(root)
    button_frame.grid(row=3, column=0, columnspan=3, pady=10)
    tk.Button(button_frame, text="Run Pipeline",
              command=lambda: start_pipeline(file_entry.get(), folder_entry.get(), transcript_text, progress_label, skip_preprocessing_var.get())
             ).grid(row=0, column=0, padx=5)
    tk.Button(button_frame, text="Load Transcription",
              command=lambda: load_transcription(file_entry.get(), folder_entry.get(), transcript_text)
             ).grid(row=0, column=1, padx=5)

    tk.Label(root, text="Transcript:").grid(row=4, column=0, sticky="nw", padx=5, pady=5)
    transcript_text = scrolledtext.ScrolledText(root, width=80, height=20)
    transcript_text.grid(row=4, column=1, columnspan=2, padx=5, pady=5)

    control_frame = tk.Frame(root)
    control_frame.grid(row=5, column=0, columnspan=3, pady=10)
    tk.Label(control_frame, text="Playback:").grid(row=0, column=0, padx=5)
    current_time_label = tk.Label(control_frame, text="00:00", width=6)
    current_time_label.grid(row=0, column=1, padx=5)
    timeline_scale = tk.Scale(control_frame, from_=0, to=100, orient=tk.HORIZONTAL, length=300, showvalue=0, resolution=0.01)
    timeline_scale.grid(row=0, column=2, padx=5)
    duration_label = tk.Label(control_frame, text="00:00", width=6)
    duration_label.grid(row=0, column=3, padx=5)
    play_button = tk.Button(control_frame, text="Start")
    play_button.grid(row=0, column=4, padx=5)
    tk.Label(control_frame, text="Volume:").grid(row=0, column=5, padx=5)
    volume_slider = tk.Scale(control_frame, from_=0, to=100, orient=tk.HORIZONTAL, length=100)
    volume_slider.set(100)
    volume_slider.grid(row=0, column=6, padx=5)

    audio_player = {"instance": None}

    def init_audio_player():
        if not file_entry.get():
            return
        try:
            audio_player["instance"] = AudioPlayer(
                file_entry.get(),
                timeline_scale,
                play_button,
                volume_slider,
                transcript_text,
                current_time_label,
                duration_label
            )
        except Exception as e:
            messagebox.showerror("Error", f"Audio player initialization error: {e}")

    def on_slider_motion(event):
        if audio_player["instance"]:
            new_pos = timeline_scale.get()
            audio_player["instance"].set_position(new_pos)
    timeline_scale.bind("<B1-Motion>", on_slider_motion)

    def on_play_pause():
        if not audio_player["instance"]:
            init_audio_player()
        if audio_player["instance"]:
            audio_player["instance"].toggle_play_pause()
    play_button.config(command=on_play_pause)

    def on_volume_change(val):
        if audio_player["instance"]:
            audio_player["instance"].set_volume(val)
    volume_slider.config(command=on_volume_change)

    file_entry.bind("<FocusOut>", lambda e: init_audio_player())

    root.mainloop()

if __name__ == "__main__":
    main()