#!/usr/bin/env bash
# Runs once, while the Codespace is being created: the packages, then CIFAR-10 and the ResNet18 weights.
# The downloads have a time limit, so a slow server never keeps the Codespace from opening:
# what is missing, the notebook downloads by itself.
start=$SECONDS
pip install --quiet --disable-pip-version-check --root-user-action=ignore -r requirements.txt
echo "packages: $((SECONDS - start)) seconds" | tee /tmp/setup_times

start=$SECONDS
timeout 120 python - <<'PY'
import torchvision
torchvision.datasets.CIFAR10.url = "https://huggingface.co/datasets/MIT-OL-AI-D/cifar-10-python/resolve/main/cifar-10-python.tar.gz"
torchvision.datasets.CIFAR10("./data", train=True, download=True)
torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
PY
echo "data and weights: exit code $?, $((SECONDS - start)) seconds" | tee -a /tmp/setup_times
rm -f data/cifar-10-python.tar.gz
exit 0
