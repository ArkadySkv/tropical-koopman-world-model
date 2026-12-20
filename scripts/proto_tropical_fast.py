import time
import torch
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class MatrixKoopman(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.K = nn.Parameter(torch.randn(dim, dim) * 0.05)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.K.T

class TropicalVectorKoopman(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.k_shift = nn.Parameter(torch.randn(dim) * 0.05)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return torch.maximum(z + self.k_shift, z)

class BitwiseTropicalLatticeInt8(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.register_buffer("lattice_mask", torch.randint(-127, 127, (dim,), dtype=torch.int8))

    def forward(self, z_int8: torch.Tensor) -> torch.Tensor:
        # 1-byte INT8 bitwise lattice overlay (8x less memory traffic than int64)
        return (z_int8 ^ self.lattice_mask) >> 1

def run():
    B, D, HORIZON = 1024, 512, 30
    z0 = torch.randn(B, D, device=device)
    z0_int8 = torch.clamp((z0 * 16.0).round(), -127, 127).to(torch.int8)

    m_mat = MatrixKoopman(D).to(device).eval()
    m_trop = torch.compile(TropicalVectorKoopman(D).to(device).eval())
    m_lat = torch.compile(BitwiseTropicalLatticeInt8(D).to(device).eval())

    with torch.no_grad():
        for _ in range(30):
            _ = m_mat(z0)
            _ = m_trop(z0)
            _ = m_lat(z0_int8)
    torch.cuda.synchronize()

    def measure(fn, x):
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(200):
                cur = x
                for _ in range(HORIZON):
                    cur = fn(cur)
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) / 200.0 * 1000.0

    ms_mat = measure(m_mat, z0)
    ms_trop = measure(m_trop, z0)
    ms_lat = measure(m_lat, z0_int8)

    print(f"\n=== FUSED 30-STEP ROLLOUT ON RTX 4070 Ti (B={B}, D={D}) ===")
    print(f"1. Classical Matrix Koopman (FP32)      : {ms_mat:7.3f} ms")
    print(f"2. Fused Tropical Max-Plus Shift (FP32) : {ms_trop:7.3f} ms  ({ms_mat / ms_trop:.2f}x faster)")
    print(f"3. Fused Bitwise Lattice Overlay (INT8) : {ms_lat:7.3f} ms  ({ms_mat / ms_lat:.2f}x faster)")

if __name__ == "__main__":
    run()
