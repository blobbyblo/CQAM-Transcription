import torch

def get_device():
  """
  Determines if a CUDA available device is detected by the current system configuration.

  Returns:
    torch.device: "cuda:0" if a CUDA-compatible GPU is available, otherwise "cpu"
  """
  return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def print_cuda_stats():
  """
  Prints CUDA Device statistics if a compatible GPU is available.
  Outputs the number of detected CUDA devices and their names.
  """
  if torch.cuda.is_available():
    print("Cuda stats:")
    num_devices = torch.cuda.device_count()
    print("Number of devices:", num_devices)

    # Iterate through all available CUDA devices and print their names
    for i in range(num_devices):
      device_name = torch.cuda.get_device_name(i)
      print(f"Device {i}: {device_name}")
  else:
    print("No Cuda stats available.")

def main():
  """
  Entry point for standalone execution.
  Determines the available device and prints CUDA statistics if applicable.
  """
  device = get_device()
  print(f"Using device: {device}")
  print_cuda_stats()

if __name__ == '__main__':
  main()
