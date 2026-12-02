import torch
import torchvision
import ultralytics

print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("Ultralytics:", ultralytics.__version__)

print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("GPU count:", torch.cuda.device_count())

    x = torch.randn(2000, 2000, device="cuda")
    y = torch.matmul(x, x)
    print("GPU computation successful:", y.shape)
else:
    print("GPU NOT AVAILABLE")
