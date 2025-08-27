import unittest
from unittest.mock import patch, MagicMock, mock_open
import json
import os
from transcription.whisper import WhisperModule


class TestWhisperModule(unittest.TestCase):

    def setUp(self):
        """Set up a WhisperModule instance with mocked dependencies."""
        self.mock_model = MagicMock()
        self.mock_model.transcribe.return_value = ([
                                                       MagicMock(start=0.0, end=5.0, text="Hello world.",
                                                                 avg_logprob=-0.5),
                                                       MagicMock(start=5.0, end=10.0, text="How are you?",
                                                                 avg_logprob=-0.4)
                                                   ], MagicMock(language="en", language_probability=0.95))

        self.whisper = WhisperModule(model_size="base", beam_size=5, force_cpu=True)
        self.whisper.model = self.mock_model  # Inject the mock model

    @patch("transcription.whisper.WhisperModel")  # Mock WhisperModel initialization
    def test_transcribe(self, mock_whisper_model):
        """Test transcribe() returns correctly structured data."""
        mock_whisper_model.return_value = self.mock_model
        audio_file = "test_audio.wav"
        result = self.whisper.transcribe(audio_file)

        expected_output = {
            "language": "en",
            "lang_confidence": 0.95,
            "segments": [
                {"start": 0.0, "end": 5.0, "text": "Hello world.", "trans_confidence": -0.5},
                {"start": 5.0, "end": 10.0, "text": "How are you?", "trans_confidence": -0.4}
            ]
        }

        self.assertEqual(result, expected_output)

    def test_apply_diarization(self):
        """Test apply_diarization() correctly assigns speakers."""
        transcription = {
            "language": "en",
            "lang_confidence": 0.95,
            "segments": [
                {"start": 0.0, "end": 5.0, "text": "Hello world."},
                {"start": 5.0, "end": 10.0, "text": "How are you?"}
            ]
        }

        diarization_segments = [
            {"start": 0.0, "end": 5.0, "speaker": "Speaker 1"},
            {"start": 5.0, "end": 10.0, "speaker": "Speaker 2"}
        ]

        result = self.whisper.apply_diarization(transcription, diarization_segments)

        expected_output = [
            {"start": 0.0, "end": 5.0, "text": "Hello world.", "speaker": "Speaker 1"},
            {"start": 5.0, "end": 10.0, "text": "How are you?", "speaker": "Speaker 2"}
        ]

        self.assertEqual(result["segments"], expected_output)

    @patch("builtins.open", new_callable=mock_open)
    @patch("json.dump")
    def test_save_json(self, mock_json_dump, mock_open_file):
        """Test save_json() writes transcription data to a JSON file."""
        transcription = {
            "language": "en",
            "lang_confidence": 0.95,
            "segments": [
                {"start": 0.0, "end": 5.0, "text": "Hello world.", "speaker": "Speaker 1"}
            ]
        }
        json_file = "test_output.json"
        self.whisper.save_json(transcription, json_file)

        mock_open_file.assert_called_once_with(json_file, "w")
        mock_json_dump.assert_called_once_with(transcription, mock_open_file(), indent=4)


if __name__ == "__main__":
    unittest.main()
