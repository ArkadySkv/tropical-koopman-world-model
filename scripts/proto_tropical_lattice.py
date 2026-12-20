"""
Minimal Prototype: Classical Matrix Koopman vs. Tropical Max-Plus Vector Shift
vs. O(1) Bitwise Tropical Lattice Overlay on RTX 4070 Ti.
"""
import time
import torch
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

# 1. Classical Matrix Koopman Operator: z_{t+1} = K @ z_t -> O(d^2)
class MatrixKoopman(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.K = nn.Parameter(torch.randn(dim, dim) * 0.05)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.K.T

# 2. Tropical Max-Plus Vector Shift: z_{t+1} = max(z_t + k_shift, z_t) -> O(d)
class TropicalVectorKoopman(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.k_shift = nn.Parameter(torch.randn(dim) * 0.05)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return torch.maximum(z + self.k_shift, z)

# 3. Bitwise Tropical Lattice Overlay (INT64 Morton/Grid Hash): O(1) bitwise XOR/AND collision & transition
class BitwiseTropicalLattice(nn.Module):
    def __init__(self, dim: int, shift_bits: int = 3):
        super().__init__()
        self.register_buffer("lattice_mask", torch.randint(0, 2**31, (dim,), dtype=torch.int64))
        self.shift_bits = shift_bits

    def quantize_to_lattice(self, z: torch.Tensor) -> torch.Tensor:
        # Quantize continuous state to ultra-small INT8/INT64 lattice cells
        return torch.clamp((z * 16.0).round(), -127, 127).to(torch.int64)

    def forward(self, z_int: torch.Tensor) -> torch.Tensor:
        # Pure bitwise lattice overlay (zero multiplications, zero float additions)
        return (z_int ^ self.lattice_mask) >> self.shift_bits

def benchmark():
    B, D, HORIZON = 1024, 512, 30  # 1024 candidate trajectories, 512 latent dims, 3.0s rollout (30 steps)
    z0 = torch.randn(B, D, device=device)

    m_mat = MatrixKoopman(D).to(device).eval()
    m_trop = TropicalVectorKoopman(D).to(device).eval()
    m_lat = BitwiseTropicalLattice(D).to(device).eval()
    z0_int = m_lat.quantize_to_lattice(z0)

    # Warmup GPU
    with torch.no_grad():
        for _ in range(20):
            _ = m_mat(z0)
            _ = m_trop(z0)
            _ = m_lat(z0_int)
    if device.type == "cuda":
        torch.cuda.synchronize()

    def measure(fn, x):
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(100):
                cur = x
                for _ in range(HORIZON):
                    cur = fn(cur)
            if device.type == "cuda":
                torch.cuda.synchronize()
        return (time.perf_counter() - t0) / 100.0 * 1000.0

    ms_mat = measure(m_mat, z0)
    ms_trop = measure(m_trop, z0)
    ms_lat = measure(m_lat, z0_int)

    print(f"\n=== 30-STEP WORLD MODEL ROLLOUT (B={B} trajectories, D={D} dims) ===")
    print(f"1. Classical Matrix Koopman O(d^2)      : {ms_mat:7.3f} ms")
    print(f"2. Tropical Max-Plus Vector Shift O(d)  : {ms_trop:7.3f} ms  ({ms_mat / ms_trop:.2f}x faster)")
    print(f"3. Bitwise Tropical Lattice Overlay     : {ms_lat:7.3f} ms  ({ms_mat / ms_lat:.2f}x faster)")

if __name__ == "__main__":
    benchmark()
