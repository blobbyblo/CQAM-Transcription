import os
import sys
import json
import logging
import argparse

from dotenv import load_dotenv
from pyannote.audio import Pipeline

# Ensure the project path is included in the system path for local module importing
project_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_path not in sys.path:
    sys.path.insert(0, project_path)

# Import utility function for CUDA device detection (if needed)
from utils.cuda_utils import get_device

# Base configuration for logging
logging.basicConfig(level=logging.INFO)

class DiarizeModule:
    """
    Diarization module that processes audio files and extracts speaker segments automatically.
    This module leverages the Hugging Face 'pyannote/speaker-diarization-3.1' pipeline.
    The model requires a Hugging Face token (with read permissions) to be set in the .env file.
    """
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # Load environment variables from the .env file
        env_path = os.path.join(project_path, '.env')
        load_dotenv(dotenv_path=env_path)

        # Load the Hugging Face API token
        hf_token = os.getenv('HF_TOKEN')
        if not hf_token:
            self.logger.error('HF_TOKEN not set')
            raise RuntimeError('HF_TOKEN not set')

        # Load the Hugging Face speaker diarization pipeline
        self.logger.info("Loading speaker diarization pipeline from Hugging Face...")
        self.pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=hf_token)
        self.logger.info("Diarization pipeline loaded successfully.")

    def diarize(self, audio_file):
        """
        Process an audio file and perform speaker diarization.

        Args:
            audio_file (str): Path to the input audio file.

        Returns:
            List[Dict]: A list of diarized segments with start time, end time, and speaker labels.
        """
        self.logger.info(f"Diarizing {audio_file}...")
        # Run the diarization pipeline on the audio file.
        diarization = self.pipeline(audio_file)

        segments = []
        # Iterate through the diarization results and format each segment.
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            segments.append({
                "start": turn.start,
                "end": turn.end,
                "speaker": speaker
            })

        self.logger.info(f"Extracted {len(segments)} segments from {audio_file}.")
        return segments

    def save_json(self, segments, json_file):
        """
        Save diarization output to a JSON file.

        Args:
            segments (List[Dict]): Processed diarization results.
            json_file (str): Path to the output JSON file.
        """
        try:
            with open(json_file, 'w') as f:
                json.dump(segments, f, indent=4)
            self.logger.info(f"Saved {len(segments)} segments to {json_file}")
        except Exception as e:
            self.logger.error(f"Failed to save segments: {e}")
            raise RuntimeError("Failed to save segments") from e

def main():
    """
    Command-line interface for running the diarization module.
    """
    parser = argparse.ArgumentParser(
        description="Diarization Module for Emergency Call Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        "audio_file",
        type=str,
        help="Path to the audio file to be diarized. (Use AudioUtils formatted .WAV files only)"
    )

    parser.add_argument(
        "--loglevel",
        type=str,
        choices=["debug", "info", "warning", "error"],
        default="info",
        help="Logging level."
    )

    args = parser.parse_args()
    logging.basicConfig(level=args.loglevel.upper())

    diarizer = DiarizeModule()
    audio_file = os.path.abspath(args.audio_file)
    audio_dir = os.path.dirname(audio_file)
    base_name = os.path.splitext(os.path.basename(audio_file))[0]
    output_json = os.path.join(audio_dir, f"{base_name}_diarization.json")

    try:
        result = diarizer.diarize(args.audio_file)
        diarizer.save_json(result, output_json)
    except Exception as e:
        print(e)

if __name__ == '__main__':
    main()