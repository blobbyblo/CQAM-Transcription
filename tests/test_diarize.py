import unittest
import os
import json
import tempfile
from unittest.mock import patch
import sys

# Import the module to be tested.
import diarization
from diarization.diarize import DiarizeModule


class TestDiarizeModule(unittest.TestCase):

    def setUp(self):
        # Backup any existing HF_TOKEN and then set a dummy token
        self.original_token = os.environ.get('HF_TOKEN')
        os.environ['HF_TOKEN'] = 'dummy_token'
        # Prevent load_dotenv from actually trying to load a file.
        patcher = patch('diarization.diarize.load_dotenv')
        self.mock_load_dotenv = patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        # Restore the original environment variable
        if self.original_token is not None:
            os.environ['HF_TOKEN'] = self.original_token
        else:
            os.environ.pop('HF_TOKEN', None)

    def test_init_without_token(self):
        # Remove HF_TOKEN from environment so that initialization fails.
        os.environ.pop('HF_TOKEN', None)
        with self.assertRaises(RuntimeError) as context:
            DiarizeModule()
        self.assertIn('HF_TOKEN not set', str(context.exception))

    def test_save_json_creates_file(self):
        diarizer = DiarizeModule()
        segments = [{'speaker': 'Speaker1', 'start': 0, 'end': 10}]
        # Create a temporary file to write JSON output.
        with tempfile.NamedTemporaryFile(delete=False, suffix='.json') as tmp_file:
            tmp_filename = tmp_file.name
        try:
            diarizer.save_json(segments, tmp_filename)
            with open(tmp_filename, 'r') as f:
                data = json.load(f)
            self.assertEqual(data, segments)
        finally:
            os.remove(tmp_filename)

    def test_main_argument_parsing_and_calls(self):
        # Simulate an audio file name.
        test_audio_file = 'test_audio.wav'
        # When the main() function computes the output file path,
        # it uses the absolute path and current working directory.
        expected_json_path = os.path.join(os.getcwd(), "test_audio_diarization.json")
        # Patch diarize and save_json to avoid actual processing.
        with patch.object(DiarizeModule, 'diarize', return_value=[{'dummy': 'result'}]) as mock_diarize, \
             patch.object(DiarizeModule, 'save_json') as mock_save_json, \
             patch('sys.argv', ['diarize.py', test_audio_file, '--loglevel', 'debug']):
            diarization.diarize.main()
            # Verify that diarize is called with the correct audio file.
            mock_diarize.assert_called_once_with(test_audio_file)
            # Verify that save_json is called with the expected output JSON path.
            mock_save_json.assert_called_once_with([{'dummy': 'result'}], expected_json_path)


if __name__ == '__main__':
    unittest.main()
