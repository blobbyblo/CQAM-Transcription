import os
import shutil
import logging
import tempfile
import argparse
import subprocess

from pathlib import Path

class AudioUtils:
  """
  Utility class for processing audio files, including format conversion,
  loudness normalization, noise reduction.
  Noise reduction remains optional as it may cause distortion or artifacts
  between certain audio files.
  Internally, the output audio is set at pcm_s16le.
  """
  
  def __init__(self, target_sample_rate=16000, target_channels=1, ebu_r128_lufs=-23.0):
    """
    Initializes the audio processing class. Arguments are automatically set at the desired values
    as per the constraints set forth by modules within the overall CQAM pipeline.

    Args:
      target_sample_rate(int): Desired sample rate of the output audio.
      target_channels(int): Desired number of audio channels.
      ebu_r128_lufs(float): Desired target loudness in LUFS per the EBU R128 standard.
    """
    self.target_sample_rate = target_sample_rate
    self.target_channels = target_channels
    self.ebu_r128_lufs = ebu_r128_lufs
    self.logger = logging.getLogger(__name__)

  def run_ffmpeg(self, command):
    """
    Basic FFmpeg wrapper with support for logging and error handling.

    Args:
      command(list): List of command-line arguments for FFmpeg.

    Returns:
      bool: True if successful, otherwise raises an error.
    """
    try:
      result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True
      )
      self.logger.debug("ffmpeg command: %s", command)
      self.logger.debug("ffmpeg output: %s", result.stderr.decode())
      return True
    except subprocess.CalledProcessError as e:
      self.logger.error("ffmpeg error: %s", e.stderr.decode())
      raise RuntimeError("ffmpeg error: %s", e.stderr.decode())

  def convert_format(self, input_path, output_path):
    """
    Converts an audio file to the target format, sample rate, and channels.

    Args:
      input_path(str): Input audio file path.
      output_path(str): Output audio file path.

    Returns:
      str: Path to the output file.
    """
    cmd = [
      "ffmpeg", "-y", "-i", input_path,
      "-ar", str(self.target_sample_rate),
      "-ac", str(self.target_channels),
      "-acodec", "pcm_s16le",
      "-hide_banner", "-loglevel", "error",
      output_path
    ]
    self.run_ffmpeg(cmd)
    return output_path

  def normalize_loudness(self, input_path, output_path):
    """
    Normalizes the loudness of an audio file based on the EBU R128 standard.

    Args:
      input_path(str): Input audio file path.
      output_path(str): Output audio file path.

    Returns:
      str: Path to the output file.
    """
    cmd = [
      "ffmpeg", "-y", "-i", input_path,
      "-filter_complex",
      f"loudnorm=I={self.ebu_r128_lufs}:LRA=11:TP=-1.5",
      "-acodec", "pcm_s16le",
      "-ar", str(self.target_sample_rate),
      "-ac", str(self.target_channels),
      "-hide_banner", "-loglevel", "error",
      output_path
    ]
    self.run_ffmpeg(cmd)
    return output_path

  # TODO: Noise Reduction
  #
  #

  def process_audio(self, input_path, output_folder, enable_noise_reduction=False):
    """
    Processes an audio file by converting its format and normalizing loudness.
    Optionally, noise reduction may be applied.

    Args:
      input_path(str): Input audio file path.
      output_path(str): Output audio file path.
      enable_noise_reduction(bool): Flag to enable noise reduction.

    Output:
      str: Path to the output file.
    """
    with tempfile.TemporaryDirectory() as temp_dir:
      # Convert audio file format.
      au_1 = os.path.join(temp_dir, "au_1.wav")
      self.convert_format(input_path, au_1)

      # Normalize audio file loudness.
      au_2 = os.path.join(temp_dir, "au_2.wav")
      self.normalize_loudness(au_1, au_2)

      # TODO: Implement noise reduction.
      # if enable_noise_reduction:
      #   au_3 = os.path.join(temp_dir, "au_3.wav")
      #   self.reduce_noise(au_2, au_3)
      #   final_output = au_3
      # else:
      final_output = au_2

      os.makedirs(os.path.abspath(output_folder), exist_ok=True)
      output_file = os.path.join(output_folder, Path(input_path).stem + ".wav")
      shutil.copy(final_output, output_file)

    return output_file


def main():
  """
  Command-line interface for the audio processing module.
  """
  parser = argparse.ArgumentParser(
    description="Audio Processing Module for Emergency Call Pipeline",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter
  )

  parser.add_argument(
    "input_path",
    type=str,
    help="Path to the audio file to be processed (any format)"
  )

  parser.add_argument(
    "output_folder",
    type=str,
    help="Path to the output folder for the processed WAV file"
  )

  parser.add_argument(
    "--enable_noise_reduction",
    action="store_true",
    help="Enable noise reduction (May distort vocals)"
  )

  parser.add_argument(
    "--loglevel",
    type=str,
    choices=["debug", "info", "warning", "error"],
    default="info",
    help="Logging level"
  )

  args = parser.parse_args()

  # Configure logging based on user input.
  logging.basicConfig(level=args.loglevel.upper())

  audioutil = AudioUtils()

  try:
    result = audioutil.process_audio(
      input_path=args.input_path,
      output_folder=args.output_folder,
      enable_noise_reduction=args.enable_noise_reduction
    )
  except Exception as e:
    print(e)

if __name__ == "__main__":
  main()
