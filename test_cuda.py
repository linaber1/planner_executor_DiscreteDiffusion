import torch
import sys

print(f"Python version: {sys.version}")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"Number of GPUs: {torch.cuda.device_count()}")
    print(f"Current GPU: {torch.cuda.current_device()}")
    print(f"GPU Name: {torch.cuda.get_device_name(0)}")
else:
    print("\nCUDA not available. Possible reasons:")
    print("1. PyTorch not compiled with CUDA support")
    print("2. CUDA runtime libraries not found")
    print("3. GPU driver issues")
    
    # Try to get more details
    try:
        print(f"\nCUDA built version: {torch.version.cuda}")
    except:
        print("No CUDA build info available")
