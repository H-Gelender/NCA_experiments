import numpy as np
from torchvision.datasets import MNIST

mnist = MNIST(
    root="./data",
    train=False,          
    download=False,  
    transform=np.asarray,
)