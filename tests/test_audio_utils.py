import unittest
from unittest.mock import patch, MagicMock
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from utils.audio_utils import AudioUtils


class TestAudioUtils(unittest.TestCase):

    def setUp(self):
        """Set up a temporary directory for testing."""
        self.temp_dir = tempfile.TemporaryDirectory()
        self.test_input_file = os.path.join(self.temp_dir.name, "test_audio.wav")
        self.test_output_dir = os.path.join(self.temp_dir.name, "output")

        # Create a dummy input file
        with open(self.test_input_file, "wb") as f:
            f.write(b"FAKE_WAV_DATA")

        self.audio_utils = AudioUtils()

    def tearDown(self):
        """Clean up temporary directory after tests."""
        self.temp_dir.cleanup()

    @patch("subprocess.run")
    def test_convert_format(self, mock_subprocess):
        """Test convert_format() calls ffmpeg with correct parameters."""
        mock_subprocess.return_value = MagicMock(stdout=b"", stderr=b"")

        output_file = os.path.join(self.temp_dir.name, "converted.wav")
        result = self.audio_utils.convert_format(self.test_input_file, output_file)

        mock_subprocess.assert_called_once_with(
            [
                "ffmpeg", "-y", "-i", self.test_input_file,
                "-ar", str(self.audio_utils.target_sample_rate),
                "-ac", str(self.audio_utils.target_channels),
                "-acodec", "pcm_s16le",
                "-hide_banner", "-loglevel", "error",
                output_file
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True
        )
        self.assertEqual(result, output_file)

    @patch("subprocess.run")
    def test_normalize_loudness(self, mock_subprocess):
        """Test normalize_loudness() calls ffmpeg with correct parameters."""
        mock_subprocess.return_value = MagicMock(stdout=b"", stderr=b"")

        output_file = os.path.join(self.temp_dir.name, "normalized.wav")
        result = self.audio_utils.normalize_loudness(self.test_input_file, output_file)

        mock_subprocess.assert_called_once_with(
            [
                "ffmpeg", "-y", "-i", self.test_input_file,
                "-filter_complex",
                f"loudnorm=I={self.audio_utils.ebu_r128_lufs}:LRA=11:TP=-1.5",
                "-acodec", "pcm_s16le",
                "-ar", str(self.audio_utils.target_sample_rate),
                "-ac", str(self.audio_utils.target_channels),
                "-hide_banner", "-loglevel", "error",
                output_file
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True
        )
        self.assertEqual(result, output_file)

    @patch("shutil.copy")
    @patch("os.makedirs")
    @patch("subprocess.run")
    def test_process_audio(self, mock_subprocess, mock_makedirs, mock_copy):
        """Test process_audio() follows the expected workflow."""
        mock_subprocess.return_value = MagicMock(stdout=b"", stderr=b"")
        mock_copy.return_value = None

        output_file = os.path.join(self.test_output_dir, "test_audio.wav")
        result = self.audio_utils.process_audio(self.test_input_file, self.test_output_dir)

        # Verify ffmpeg is called twice (convert + normalize)
        self.assertEqual(mock_subprocess.call_count, 2)

        # Verify output file is copied to destination (ignore full path)
        mock_copy.assert_called_once_with(
            unittest.mock.ANY,  # Ignore unpredictable temp dir
            output_file
        )

        self.assertEqual(result, output_file)


if __name__ == "__main__":
    unittest.main()
