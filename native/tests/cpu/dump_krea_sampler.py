import hashlib
import struct
import sys
from types import SimpleNamespace

import comfy.options

comfy.options.enable_args_parsing()

import torch
from comfy import latent_formats, model_sampling, samplers
from comfy.k_diffusion.sampling import sample_euler


class Model:
    sampling = model_sampling.ModelSamplingFlux()

    def get_model_object(self, name):
        assert name == "model_sampling"
        return self.sampling


def schedule(kind, steps, denoise=1.0):
    return samplers.KSampler(Model(), steps, "cpu", "euler", kind, denoise).sigmas


def emit(name, tensor):
    raw = tensor.numpy().astype("<f4", copy=False).tobytes()
    bits = [f"0x{word:08x}" for (word,) in struct.iter_unpack("<I", raw)]
    print(f"constexpr std::array<std::uint32_t, {len(bits)}> {name} = {{")
    for i in range(0, len(bits), 8):
        print("    " + ", ".join(bits[i : i + 8]) + ",")
    print("};")


const = model_sampling.CONST()
wan = latent_formats.Wan21()


def sample(name, sigmas, noise, latent, velocity):
    if torch.count_nonzero(latent):
        latent = wan.process_in(latent)
    x = const.noise_scaling(sigmas[0], noise, latent)
    emit(f"k_{name}_entry", x)
    samples = sample_euler(
        lambda x, sigma, **_: const.calculate_denoised(sigma, velocity, x),
        x,
        sigmas,
        disable=True,
    )
    out = const.inverse_noise_scaling(sigmas[-1], samples)
    emit(f"k_{name}_exit", out)
    return wan.process_out(out)


assert "--cpu" in sys.argv and not torch.cuda.is_available()
full_table = Model.sampling.sigmas.numpy().astype("<f4", copy=False).tobytes()
print(f'constexpr char k_flux_sha256[] = "{hashlib.sha256(full_table).hexdigest()}";')
emit("k_beta9", schedule("beta", 9))
emit("k_simple12", schedule("simple", 12))
emit("k_partial12", schedule("simple", 12, 0.75))
emit("k_truncated12", schedule("simple", 12, 0.77))
emit("k_deduplicated", samplers.beta_scheduler(SimpleNamespace(sigmas=Model.sampling.sigmas[::4999]), 9))

ramp = torch.arange(32, dtype=torch.float32).reshape(1, 16, 1, 1, 2)
noise = (ramp - 11) / 7
encoded = (13 - ramp) / 11
velocity = (ramp - 17) / 9
emit("k_noise", noise)
emit("k_encoded", encoded)
emit("k_velocity", velocity)

partial = schedule("simple", 12, 0.75)
sample("partial", partial[:2], noise, encoded, velocity)
scene = schedule("beta", 9)
first = sample("first", scene[:2], noise, torch.zeros_like(noise), velocity)
sample("rest", scene[1:], torch.zeros_like(noise), first, -velocity)
