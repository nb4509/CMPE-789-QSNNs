"""Memory and energy formulas for the LIF network. Called from analysis.py.

Memory = storage of weights, biases, membrane potentials and buffers.

Energy per image = number of operations x energy of one operation:
  * first layer   current encoding: every pixel x every weight, every step = 784 x hidden x T MACs
                  spike encodings:  each input spike adds its hidden weights = input spikes x hidden additions
  * second layer  each hidden spike adds its 10 weights                     = hidden spikes x 10 additions
  * neurons       every neuron updates its membrane every step              = T x (hidden + 10) updates
Energies are Horowitz (ISSCC 2014, 45 nm). There is no int4 figure, so int8 figures stand in.
Membranes stay float32, so neuron updates always cost the float32 MAC.

Spike storage (event-driven) = every spike of one image stored as an event:
  bits per event = ceil(log2(neurons in the layer)) + ceil(log2(T))   (address + time step)
"""
import math
ENERGY_PJ = {                       # energy of one operation, picojoules
    "fp32": {"mac": 4.6, "add": 0.9},
    "int4": {"mac": 0.23, "add": 0.03},
}


def precision(config):
    return "fp32" if config["num_bits"] is None else f"int{config['num_bits']}"


def memory_kb(config):
    """Storage in KB (1 KB = 1,024 bytes)."""
    n_in, n_h, n_out = 28 * 28, config["num_hidden"], 10
    wb = 32 if config["num_bits"] is None else config["num_bits"]
    input_bits = 8 if config["encoding"] == "current" else 1      # a pixel, or one spike bit
    bits = {
        "weights": (n_in * n_h + n_h * n_out) * wb + (n_h + n_out) * 32,   # weights + float32 biases
        "membranes": (n_h + n_out) * 32,
        "buffers": n_in * input_bits + (n_h + n_out) * 32 + (n_h + n_out),  # input, currents, spike bits
    }
    kb = {f"{k}_KB": v / 8 / 1024 for k, v in bits.items()}
    kb["memory_KB"] = sum(kb.values())
    return kb


def event_bits(n_neurons, num_steps):
    """Bits to store one spike as an event: which neuron (address) + which time step."""
    return math.ceil(math.log2(n_neurons)) + math.ceil(math.log2(num_steps))


def spike_storage_kb(config, input_spikes, hidden_spikes, output_spikes):
    """Event-driven storage of one image's spikes (address-event representation):
    each spike is stored as (neuron address, time step), so storage grows with the spike count.
    Current encoding's input is not spikes: it is stored as 784 pixels of 8 bits."""
    n_in, n_h, n_out, T = 28 * 28, config["num_hidden"], 10, config["num_steps"]
    input_bits = n_in * 8 if config["encoding"] == "current" else input_spikes * event_bits(n_in, T)
    bits = {
        "input_events": input_bits,
        "hidden_events": hidden_spikes * event_bits(n_h, T),
        "output_events": output_spikes * event_bits(n_out, T),
    }
    kb = {f"{k}_KB": v / 8 / 1024 for k, v in bits.items()}
    kb["spike_storage_KB"] = sum(kb.values())
    return kb


def energy_uj(config, input_spikes, hidden_spikes):
    """Energy per image in microjoules, from the average spike counts per image."""
    n_in, n_h, n_out, T = 28 * 28, config["num_hidden"], 10, config["num_steps"]
    e = ENERGY_PJ[precision(config)]
    if config["encoding"] == "current":
        fc1_ops, fc1_pj = n_in * n_h * T, n_in * n_h * T * e["mac"]
    else:
        fc1_ops, fc1_pj = input_spikes * n_h, input_spikes * n_h * e["add"]
    fc2_ops = hidden_spikes * n_out
    neuron_ops = T * (n_h + n_out)
    parts = {
        "fc1_uJ": fc1_pj / 1e6,
        "fc2_uJ": fc2_ops * e["add"] / 1e6,
        "neuron_uJ": neuron_ops * ENERGY_PJ["fp32"]["mac"] / 1e6,
    }
    parts["energy_uJ"] = sum(parts.values())
    return {"fc1_ops": fc1_ops, "fc2_ops": fc2_ops, "neuron_ops": neuron_ops, **parts}