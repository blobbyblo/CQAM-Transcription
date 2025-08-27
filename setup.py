from setuptools import setup, find_packages

with open("requirements.txt", encoding="utf-8") as f:
    requirements = f.read().splitlines()

setup(
    name="CQAMTranscriber",
    version="0.0.1",
    packages=find_packages(),
    install_requires=requirements,
    author="OU CS Capstone Spring 2025 Group F",
    description="A locally hosted audio transcription and diarization solution",
    url="https://github.com/Salsasp/GroupF_CapstoneSpring25",
    python_requires=">=3.12",
)
