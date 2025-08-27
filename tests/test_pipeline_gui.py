import unittest
from unittest.mock import patch, MagicMock, mock_open
import threading
import json
import os
import tkinter as tk
from gui.app import run_pipeline, load_transcription, start_pipeline

class TestPipelineGUI(unittest.TestCase):

    def setUp(self):
        """Set up a mock GUI environment with necessary widgets."""
        self.root = tk.Tk()
        self.transcript_widget = tk.Text(self.root)
        self.progress_label = tk.Label(self.root, text="Idle")

    @patch("gui.app.AudioUtils")
    @patch("gui.app.DiarizeModule")
    @patch("gui.app.WhisperModule")
    def test_run_pipeline(self, MockWhisperModule, MockDiarizeModule, MockAudioUtils):
        """Test run_pipeline() processes the audio correctly and updates GUI elements."""
        # Mock methods for each processing step
        mock_audio_util = MockAudioUtils.return_value
        mock_audio_util.process_audio.return_value = "processed_audio.wav"

        mock_diarizer = MockDiarizeModule.return_value
        mock_diarizer.diarize.return_value = [{"start": 0.0, "end": 5.0, "speaker": "Speaker 1"}]
        mock_diarizer.save_json.return_value = None

        mock_whisper = MockWhisperModule.return_value
        mock_whisper.transcribe.return_value = {
            "language": "en",
            "lang_confidence": 0.95,
            "segments": [
                {"start": 0.0, "end": 5.0, "text": "Hello world.", "speaker": "Speaker 1"}
            ]
        }
        mock_whisper.save_json.return_value = None

        # Call run_pipeline
        run_pipeline("test_audio.wav", "output_folder", self.transcript_widget, self.progress_label, skip_preprocessing=False)

        # Verify the expected calls
        mock_audio_util.process_audio.assert_called_once_with("test_audio.wav", "output_folder")
        mock_diarizer.diarize.assert_called_once_with("processed_audio.wav")
        mock_whisper.transcribe.assert_called_once_with("processed_audio.wav")

        # Verify transcript widget contains expected text
        transcript_text = self.transcript_widget.get("1.0", tk.END).strip()
        self.assertIn("Speaker 1: Hello world.", transcript_text)

    @patch("builtins.open", new_callable=mock_open)
    @patch("json.load")
    def test_load_transcription(self, mock_json_load, mock_open_file):
        """Test load_transcription() correctly loads a transcription from file."""
        # Mock transcription content
        mock_json_load.return_value = {
            "language": "en",
            "lang_confidence": 0.95,
            "segments": [
                {"start": 0.0, "end": 5.0, "text": "Hello world.", "speaker": "Speaker 1"}
            ]
        }

        # Call load_transcription
        load_transcription("test_audio.wav", "output_folder", self.transcript_widget)

        # Verify file open was called
        mock_open_file.assert_called_once_with("output_folder/test_audio_transcription.json", "r")

        # Verify transcript widget contains expected text
        transcript_text = self.transcript_widget.get("1.0", tk.END).strip()
        self.assertIn("Speaker 1: Hello world.", transcript_text)

    @patch("threading.Thread")
    def test_start_pipeline(self, MockThread):
        """Test start_pipeline() spawns a new thread for running the pipeline."""
        mock_thread_instance = MagicMock()
        MockThread.return_value = mock_thread_instance

        start_pipeline("test_audio.wav", "output_folder", self.transcript_widget, self.progress_label, skip_preprocessing=True)

        # Ensure a new thread was started
        MockThread.assert_called_once()
        mock_thread_instance.start.assert_called_once()

if __name__ == "__main__":
    unittest.main()