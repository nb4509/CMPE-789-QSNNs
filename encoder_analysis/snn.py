"""A plain LIF spiking network on MNIST / Fashion-MNIST, with four input encodings.

The notebook does not need to call this file directly: use analysis.py.
"""
import copy
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import snntorch as snn
import snntorch.functional as SF
from snntorch import spikegen
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

try:
    import brevitas.nn as qnn          # only needed for quantized (int4) runs
except ImportError:
    qnn = None

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BASE_CONFIG = {
    "dataset": "MNIST",        # "MNIST" or "FMNIST"
    "data_dir": "./data/",
    "results_dir": "results",
    "encoding": "current",     # "current", "rate", "latency" or "delta"
    "num_bits": None,          # None = float32 weights, 4 = int4 weights
    "num_steps": 25,           # time steps per image
    "num_hidden": 1000,
    "beta": 0.95,              # membrane decay per step
    "threshold": 1.0,
    "num_epochs": 10,
    "patience": 5,            # stop after this many epochs without a new best
    "batch_size": 128,
    "lr": 5e-4,
    "seed": 0,
    "trial": 1,
}


# ---------------------------------------------------------------------------
# Encoders: each turns images [batch, 784] into network input [time, batch, 784]
# ---------------------------------------------------------------------------
class CurrentEncoder:
    """Current (direct) encoding: the pixel values themselves, fed in at every time step.
    The input is real-valued, not spikes, so the first layer does full multiply-accumulates."""
    spiking = False

    def __init__(self, num_steps):
        self.num_steps = num_steps

    def __call__(self, x):
        return x.unsqueeze(0).repeat(self.num_steps, 1, 1)


class RateEncoder:
    """Rate encoding: each pixel spikes at random, with probability = its brightness."""
    spiking = True

    def __init__(self, num_steps):
        self.num_steps = num_steps

    def __call__(self, x):
        return spikegen.rate(x, num_steps=self.num_steps)


class LatencyEncoder:
    """Latency encoding: each pixel spikes once at most; brighter pixels spike earlier."""
    spiking = True

    def __init__(self, num_steps, tau=5):
        self.num_steps, self.tau = num_steps, tau

    def __call__(self, x):
        return spikegen.latency(x, num_steps=self.num_steps, tau=self.tau, threshold=0.01,
                                clip=True, normalize=True, linear=True)


class DeltaEncoder:
    """Delta encoding: a pixel spikes when it changes by more than a threshold.
    A still image only changes at the first step, so all spikes arrive at step 0."""
    spiking = True

    def __init__(self, num_steps, threshold=0.1):
        self.num_steps, self.threshold = num_steps, threshold

    def __call__(self, x):
        return spikegen.delta(x.unsqueeze(0).repeat(self.num_steps, 1, 1), threshold=self.threshold)


ENCODERS = {"current": CurrentEncoder, "rate": RateEncoder, "latency": LatencyEncoder, "delta": DeltaEncoder}


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------
class Net(nn.Module):
    """784 inputs -> hidden LIF layer -> 10 output LIF neurons.
    snn.Leaky applies a surrogate gradient (arctan) by default, which BPTT needs:
    the spike itself is a step function, whose true gradient is zero."""

    def __init__(self, config):
        super().__init__()
        n_in, n_h, n_out = 28 * 28, config["num_hidden"], 10
        if config["num_bits"] is None:
            self.fc1 = nn.Linear(n_in, n_h)
            self.fc2 = nn.Linear(n_h, n_out)
        else:
            if qnn is None:
                raise ImportError("int4 runs need brevitas: pip install brevitas")
            self.fc1 = qnn.QuantLinear(n_in, n_h, bias=True, weight_bit_width=config["num_bits"])
            self.fc2 = qnn.QuantLinear(n_h, n_out, bias=True, weight_bit_width=config["num_bits"])
        self.lif1 = snn.Leaky(beta=config["beta"], threshold=config["threshold"])
        self.lif2 = snn.Leaky(beta=config["beta"], threshold=config["threshold"])
        self.encoder = ENCODERS[config["encoding"]](config["num_steps"])

    def forward(self, images):
        """Returns output spikes [T, batch, 10], hidden spikes [T, batch, hidden] and the input [T, batch, 784]."""
        inputs = self.encoder(images.flatten(1))
        mem1, mem2 = self.lif1.init_leaky(), self.lif2.init_leaky()
        spk1_rec, spk2_rec = [], []
        for x_t in inputs:                                  # one time step at a time
            spk1, mem1 = self.lif1(self.fc1(x_t), mem1)
            spk2, mem2 = self.lif2(self.fc2(spk1), mem2)
            spk1_rec.append(spk1)
            spk2_rec.append(spk2)
        return torch.stack(spk2_rec), torch.stack(spk1_rec), inputs


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def get_loaders(config, max_train=None, max_test=None, shuffle=True):
    transform = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.Grayscale(),
        transforms.ToTensor(),
        transforms.Normalize((0,), (1,)),
    ])
    cls = {"MNIST": datasets.MNIST, "FMNIST": datasets.FashionMNIST}[config["dataset"]]
    root = os.path.expanduser(config["data_dir"])
    trainset = cls(root, train=True, download=True, transform=transform)
    testset = cls(root, train=False, download=True, transform=transform)
    if max_train:
        trainset = Subset(trainset, range(max_train))
    if max_test:
        testset = Subset(testset, range(max_test))
    bs = config["batch_size"]
    return DataLoader(trainset, batch_size=bs, shuffle=shuffle), DataLoader(testset, batch_size=bs)


# ---------------------------------------------------------------------------
# Training and testing
# ---------------------------------------------------------------------------
def run_name(config):
    precision = "fp32" if config["num_bits"] is None else f"int{config['num_bits']}"
    return f"{config['dataset']}_{config['encoding']}_{precision}_t{config['trial']}"


def ckpt_path(config):
    return os.path.join(config["results_dir"], "checkpoints", run_name(config) + ".pt")


@torch.no_grad()
def test(net, loader):
    """Accuracy in %: the predicted class is the output neuron with the most spikes."""
    net.eval()
    correct = total = 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        spk_out, _, _ = net(images)
        correct += (spk_out.sum(0).argmax(1) == labels).sum().item()
        total += len(labels)
    return 100 * correct / total


def train(config):
    """Train one model with BPTT. Saves a checkpoint after every epoch and resumes from it
    if the notebook was interrupted. Returns the per-epoch history."""
    path = ckpt_path(config)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    seed = config["seed"] + config["trial"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

    net = Net(config).to(DEVICE)
    trainloader, testloader = get_loaders(config)
    loss_fn = SF.mse_count_loss(correct_rate=0.8, incorrect_rate=0.2)
    optimizer = torch.optim.Adam(net.parameters(), lr=config["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["num_epochs"] * len(trainloader))

    state = {"epoch": -1, "history": [], "best_acc": -1.0, "best_epoch": -1, "best_net": None, "done": False}
    if os.path.exists(path):
        state = torch.load(path, map_location=DEVICE, weights_only=False)
        if state["done"]:
            print(f"{run_name(config)}: already trained (best {state['best_acc']:.2f}%)")
            return pd.DataFrame(state["history"])
        net.load_state_dict(state["net"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        print(f"{run_name(config)}: resuming from epoch {state['epoch'] + 1}")

    for epoch in range(state["epoch"] + 1, config["num_epochs"]):
        net.train()
        losses = []
        for images, labels in trainloader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            spk_out, _, _ = net(images)
            loss = loss_fn(spk_out, labels)
            optimizer.zero_grad()
            loss.backward()                      # backpropagation through time
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())

        acc = test(net, testloader)
        state["history"].append({"epoch": epoch, "train_loss": float(np.mean(losses)), "test_acc": acc})
        print(f"{run_name(config)}  epoch {epoch:3d}  loss {np.mean(losses):.4f}  test acc {acc:.2f}%")
        if acc > state["best_acc"]:
            state.update(best_acc=acc, best_epoch=epoch, best_net=copy.deepcopy(net.state_dict()))
        state.update(epoch=epoch, net=net.state_dict(), optimizer=optimizer.state_dict(),
                     scheduler=scheduler.state_dict(),
                     done=epoch == config["num_epochs"] - 1 or epoch - state["best_epoch"] >= config["patience"])
        torch.save(state, path + ".tmp")
        os.replace(path + ".tmp", path)          # never leaves a half-written checkpoint
        if state["done"]:
            break
    return pd.DataFrame(state["history"])


def load_model(config):
    """The trained network with its best weights, or None if it has not been trained."""
    path = ckpt_path(config)
    if not os.path.exists(path):
        return None
    state = torch.load(path, map_location=DEVICE, weights_only=False)
    net = Net(config).to(DEVICE)
    net.load_state_dict(state["best_net"] or state["net"])
    net.eval()
    return net


def load_history(config):
    path = ckpt_path(config)
    if not os.path.exists(path):
        return None
    return pd.DataFrame(torch.load(path, map_location="cpu", weights_only=False)["history"])


@torch.no_grad()
def record(net, loader):
    """Spike activity per image: input spikes (0 for current encoding), hidden and output spike rates."""
    net.eval()
    out = {"input_spikes": [], "hidden_rate": [], "output_rate": [], "labels": []}
    for images, labels in loader:
        spk_out, spk_hid, inputs = net(images.to(DEVICE))
        T = spk_out.shape[0]
        n_in = inputs.sum(dim=(0, 2)) if net.encoder.spiking else torch.zeros(len(labels), device=DEVICE)
        out["input_spikes"].append(n_in.cpu())
        out["hidden_rate"].append((spk_hid.sum(0) / T).cpu())
        out["output_rate"].append((spk_out.sum(0) / T).cpu())
        out["labels"].append(labels)
    return {k: torch.cat(v).numpy() for k, v in out.items()}