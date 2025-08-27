import os
import sys
import json
import logging
import argparse

from faster_whisper import WhisperModel

# Ensure project path is included in sys.path for module imports.
project_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_path not in sys.path:
  sys.path.insert(0, project_path)

# Import CUDA device utility.
from utils.cuda_utils import get_device

# Configure basic logging.
logging.basicConfig(level=logging.INFO)

class WhisperModule:
  """
  Custom wrapper for the Faster-Whisper transcription model.
  Enables transcription and diarization integration with JSON output.
  """
  def __init__(self, model_size="base", beam_size=5, force_cpu=False):
    """
    Initializes the Whisper model with the specified parameters.

    Args:
      model_size(str): The Whisper model to load ("tiny", "base", "small", etc.)
      beam_size(int): Beam/path search size for decoding.
      force_cpu(bool): Forces CPU if a CUDA-compatible system is not supported or not wanted.
    """
    self.logger = logging.getLogger(__name__)
    self.model_size = model_size
    self.beam_size = beam_size
    self.force_cpu = force_cpu

    # Determine execution device.
    device = get_device().type
    if force_cpu:
      device = "cpu"

    self.logger.info(f'Loading model Whisper-{self.model_size} on device: {device}')
    compute_type = "float16" if (device != "cpu") else "int8"
    
    try:
      self.model = WhisperModel(model_size, device=device, compute_type=compute_type)
      self.logger.info(f'Whisper-{self.model_size} loaded')
    except Exception as e:
      self.logger.error(f'Whisper loading failed with error: {e}')
      raise Exception(f'Whisper loading failed with error: {e}')

  def transcribe(self, audio_file):
    self.logger.info(f'Transcribing audio file {audio_file}')
    try:
      segments, info = self.model.transcribe(
        audio_file,
        beam_size=self.beam_size
      )
    except Exception as e:
      self.logger.error(f'Whisper transcription failed with error: {e}')
      raise Exception(f'Whisper transcription failed with error: {e}')

    transcription = {
      "language": info.language if hasattr(info, "language") else "en",
      "lang_confidence": info.language_probability if hasattr(info, "language_probability") else 0,
      "segments": []
    }

    for segment in segments:
      transcription["segments"].append({
        "start": segment.start,
        "end": segment.end,
        "text": segment.text,
        "trans_confidence": segment.avg_logprob if hasattr(segment, "avg_logprob") else 0
      })

    return transcription

  def apply_diarization(self, transcription, diarization_segments):
    for segment in transcription["segments"]:
      start = segment["start"]
      end = segment["end"]
      best_overlap = 0
      assigned_speaker = None

      for diarized_segment in diarization_segments:
        diarized_start = diarized_segment.get("start", 0)
        diarized_end = diarized_segment.get("end", 0)
        overlap_start = max(start, diarized_start)
        overlap_end = min(end, diarized_end)
        overlap = max(0, overlap_end - overlap_start)
        if overlap > best_overlap:
          best_overlap = overlap
          assigned_speaker = diarized_segment.get("speaker", "unknown")

      segment["speaker"] = assigned_speaker if assigned_speaker is not None else "unknown"

    return transcription

  def save_json(self, transcription, json_file):
    """
    Saves the transcription data to the output JSON.

    Args:
      transcription(Dict): Transcribed text dictionary data.
      json_file(str): JSON output file path.
    """
    for segment in transcription["segments"]:
      if segment.get("speaker") is None:
        segment["speaker"] = "unknown"
    try:
      with open(json_file, 'w') as f:
        json.dump(transcription, f, indent=4)
      self.logger.info(f'Whisper transcription saved to {json_file}')
    except Exception as e:
      self.logger.error(f'Whisper transcription failed with error: {e}')
      raise Exception(f'Whisper transcription failed with error: {e}')

def main():
  """
  Command-line interface for the Whisper transcription module.
  """
  parser = argparse.ArgumentParser(
    description="Transcription Module using Whisper (faster-whisper)",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter
  )

  parser.add_argument(
    "audio_file",
    type=str,
    help="Path to the audio file to be transcribed (use AudioUtils formatted .WAV files only)"
  )

  parser.add_argument(
    "--model_size",
    type=str,
    default="base",
    help="Whisper model size to use (e.g., tiny, base, small, medium, large)"
  )

  parser.add_argument(
    "--beam_size",
    type=int,
    default=5,
    help="Beam size for transcription decoding"
  )

  parser.add_argument(
    "--force_cpu",
    type=bool,
    default=False,
    help="Force CPU mode on systems where CUDA is not properly configured"
  )

  parser.add_argument(
    "--loglevel",
    type=str,
    choices=["debug", "info", "warning", "error"],
    default="info",
    help="Logging level"
  )

  args = parser.parse_args()
  logging.basicConfig(level=args.loglevel.upper())

  transcriber = WhisperModule(
    model_size=args.model_size,
    beam_size=args.beam_size,
    force_cpu=args.force_cpu
  )

  audio_file = os.path.abspath(args.audio_file)
  audio_dir = os.path.dirname(audio_file)
  base_name = os.path.splitext(os.path.basename(audio_file))[0]
  output_json = os.path.join(audio_dir, f"{base_name}_transcription.json")

  try:
    transcription = transcriber.transcribe(audio_file)

    diarization_file = os.path.join(audio_dir, f"{base_name}_diarization.json")
    if os.path.exists(diarization_file):
      transcriber.logger.info(f"Found diarization file: {diarization_file}. Applying diarization data.")
      with open(diarization_file, 'r') as f:
        diarization_segments = json.load(f)
      transcription = transcriber.apply_diarization(transcription, diarization_segments)

    transcriber.save_json(transcription, output_json)
  except Exception as e:
    print(e)

if __name__ == '__main__':
  main()
