import unittest
from unittest.mock import patch
import torch
from utils.cuda_utils import get_device, print_cuda_stats

class TestCudaFunctions(unittest.TestCase):

    @patch("torch.cuda.is_available", return_value=True)
    @patch("torch.cuda.device_count", return_value=2)
    @patch("torch.cuda.get_device_name", side_effect=lambda i: f"Fake GPU {i}")
    def test_print_cuda_stats_with_cuda(self, mock_name, mock_count, mock_available):
        """Test print_cuda_stats when CUDA is available."""
        with patch("builtins.print") as mock_print:
            print_cuda_stats()
            mock_print.assert_any_call("Cuda stats:")
            mock_print.assert_any_call("Number of devices:", 2)
            mock_print.assert_any_call("Device 0: Fake GPU 0")
            mock_print.assert_any_call("Device 1: Fake GPU 1")

    @patch("torch.cuda.is_available", return_value=False)
    def test_print_cuda_stats_without_cuda(self, mock_available):
        """Test print_cuda_stats when CUDA is not available."""
        with patch("builtins.print") as mock_print:
            print_cuda_stats()
            mock_print.assert_any_call("No Cuda stats available.")

    @patch("torch.cuda.is_available", return_value=True)
    def test_get_device_cuda(self, mock_available):
        """Test get_device() when CUDA is available."""
        self.assertEqual(get_device(), torch.device("cuda:0"))

    @patch("torch.cuda.is_available", return_value=False)
    def test_get_device_cpu(self, mock_available):
        """Test get_device() when CUDA is not available."""
        self.assertEqual(get_device(), torch.device("cpu"))

if __name__ == "__main__":
    unittest.main()
