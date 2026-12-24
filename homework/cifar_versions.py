"""CIFAR-10 in three versions, for the home exercise.

    from cifar_versions import cifar10
    trainset = cifar10('distorted', train=True, transform=transform)

    baseline    the original images
    distorted   a blur, and noise on every pixel
    extreme     a strong change of lighting, a crop (only a part of the image, enlarged back to 32 x 32),
                and a little noise

The labels do not change. Every call gives the same images again (a fixed seed), so runs can be compared.
Run this file to save a picture of the same 8 images in the three versions:  python cifar_versions.py
"""
import numpy as np
import torchvision
from PIL import Image, ImageFilter

VERSIONS = ('baseline', 'distorted', 'extreme')
URL = 'https://huggingface.co/datasets/MIT-OL-AI-D/cifar-10-python/resolve/main/cifar-10-python.tar.gz'


def distorted(image, rng):
    """Blur, then Gaussian noise with a standard deviation of 12 (of 255)."""
    blurred = np.asarray(Image.fromarray(image).filter(ImageFilter.GaussianBlur(0.7)), dtype=np.float32)
    return np.clip(blurred + rng.normal(0, 12, image.shape), 0, 255).astype(np.uint8)


def extreme(image, rng):
    """Lighting: every pixel times a number between 0.3 and 2.0. Crop: a random 16 x 16 part, enlarged.
    Then Gaussian noise with a standard deviation of 10."""
    lit = np.clip(image.astype(np.float32) * rng.uniform(0.3, 2.0), 0, 255).astype(np.uint8)
    top, left = rng.integers(0, 17, size=2)
    part = Image.fromarray(lit[top:top + 16, left:left + 16]).resize((32, 32), Image.BILINEAR)
    noisy = np.asarray(part, dtype=np.float32) + rng.normal(0, 10, (32, 32, 3))
    return np.clip(noisy, 0, 255).astype(np.uint8)


def cifar10(version, train, transform=None, root='./data'):
    """torchvision's CIFAR10 data set, with the images of the version asked for."""
    if version not in VERSIONS:
        raise ValueError('version must be one of %s, got %r' % (VERSIONS, version))
    torchvision.datasets.CIFAR10.url = URL   # the same file from a faster server; torchvision checks it
    dataset = torchvision.datasets.CIFAR10(root=root, train=train, download=True, transform=transform)
    if version != 'baseline':
        change = distorted if version == 'distorted' else extreme
        rng = np.random.default_rng(VERSIONS.index(version) * 10 + int(train))
        dataset.data = np.stack([change(image, rng) for image in dataset.data])
    return dataset


if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 8, figsize=(12, 5))
    for row, version in zip(axes, VERSIONS):
        data = cifar10(version, train=False)
        for j, ax in enumerate(row):
            ax.imshow(data.data[j])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(data.classes[data.targets[j]], fontsize=9)
        row[0].set_ylabel(version, fontsize=11)
    fig.tight_layout()
    fig.savefig('cifar_versions.png', dpi=130)
    print('saved cifar_versions.png')
