# GroupF_CS4273Spring2025

Group F: Norman Police Call Transcription System

This project is all about helping the Norman Police Department by creating software to turn audio from 911 calls into written text. The software identifies who’s speaking (the caller or dispatcher) and keeps everything private by following HIPAA rules. It’s designed to run locally on their servers to keep sensitive info safe.

When transcribing medical calls between callers and dispatchers, the core functionality is split into two main subsections: Transcription and Diarization. Over time, our project has evolved to include an advanced graphical user interface (GUI) to simplify operations and provide real-time feedback.

A [Technical Overview](https://docs.google.com/document/d/10TCDaB3FFTAq_Fr37v5BgbAENiYgO60k9dTPRkVMCDc/edit?usp=sharing) can be found via this link provided for a higher level view of the project and its objectives.

## Technologies

- **OpenAI Whisper**  
  Transcribes the audio from 911 calls into text and serves as the backbone for the transcription process.

- **Pyannote**  
  Enables clear differentiation of speakers in the transcription output by assigning unique speaker IDs.

- **Tkinter (UI)**  
  Provides a front-end interface with several advanced features.

- **Pygame**  
  Used for audio playback, enabling precise control over the audio timeline and position.

## Setup

1. **Create a Python virtual environment**

   ```bash
   python -m venv venv  # Create virtual environment
   source venv/bin/activate  # Activate on macOS/Linux
   venv\Scripts\activate  # Activate on Windows
   ```

2. **Install project dependencies**

   ```bash
   python setup.py install
   # or
   pip install -r requirements.txt
   ```

3. **FFmpeg**  
   Ensure that FFmpeg is installed and added to your system PATH, as it is used by the audio preprocessing module.

4. **Hugging Face Token**  
   Create a [Hugging Face token](https://huggingface.co/docs/hub/en/security-tokens) with read permissions. Set this token in the `.env` file located in the project root.

## Usage

### Command Line

You can run the individual scripts via the command line:

- **Audio Preprocessing**

  ```bash
  python utils/audio_utils.py <input_audio> <output_folder>
  ```

- **Diarization**

  ```bash
  python diarization/diarize.py <input_audio> --loglevel info
  ```

- **Transcription**

  ```bash
  python transcription/whisper.py <input_audio> --model_size base --beam_size 5 --force_cpu False --loglevel info
  ```

### Graphical User Interface (GUI)

Run the GUI with the following command:

```bash
python gui/app.py
```

The GUI allows you to:

- **Browse** for a source audio file and output folder.
- Run the complete processing pipeline (diarization + transcription) and display the transcript with dynamic speaker labels.
- Control audio playback with a draggable timeline, start/pause/resume button, and volume slider.
- Automatically highlight the transcript segment corresponding to the current audio playback time.
- Load previous transcriptions from the output folder.

## Unit Testing

Unit tests are provided to ensure that all components function properly. Note that the pipelines are mocked within the unit tests.

```bash
python -m unittest discover
```
