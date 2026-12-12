"""Zero-dependency NVRTC fused FP64 CUDA C kernel for Hybrid Impulse-ODE tumour kinetics."""

from __future__ import annotations

import ctypes
import math
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from rfie.physics.repair_cuda import validate_schedule_tensors
from rfie.physics.tumor_ode_cuda import (
    BatchedSiteKinetics,
    SiteKineticsParams,
    TumorOdeResult,
    _bcast,
    _kfield,
    simulate_tumor_ode_cuda,
)

_CUDA_SRC = r"""
extern "C" __global__ void hybrid_impulse_ode_f64(
    const double* __restrict__ d_gy,
    const double* __restrict__ t_h,
    const double* __restrict__ dr_h,
    const unsigned char* __restrict__ mask,
    const double* __restrict__ p_all,
    double* __restrict__ out_ns,
    double* __restrict__ out_nr,
    double* __restrict__ out_nh,
    double* __restrict__ out_nd,
    double* __restrict__ out_mt,
    double* __restrict__ out_cons,
    double* __restrict__ out_vjump,
    const int B,
    const int n_fx,
    const double dt_sub
) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;

    const double ik = p_all[0 * B + b], in0 = p_all[1 * B + b], lte = p_all[2 * B + b];
    const double pr = p_all[3 * B + b], ltr = p_all[4 * B + b], gs = p_all[5 * B + b];
    const double rr = p_all[6 * B + b], omrr = p_all[7 * B + b], ltc = p_all[8 * B + b];
    const double n0 = p_all[9 * B + b], fs0 = p_all[10 * B + b], fr0 = p_all[11 * B + b];
    const double fh0 = p_all[12 * B + b], alpha_s = p_all[13 * B + b], beta_s = p_all[14 * B + b];
    const double a_r = p_all[15 * B + b], b_r = p_all[16 * B + b];
    const double a_h = p_all[17 * B + b], b_h = p_all[18 * B + b];
    const double t_k = p_all[19 * B + b], mu_t = p_all[20 * B + b];
    const double v_stroma = p_all[21 * B + b], kappa_vol = p_all[22 * B + b];
    const double eta_d = p_all[23 * B + b];

    double ns = fs0 * n0, nr = fr0 * n0, nh = fh0 * n0, nd = 0.0, mt = 0.0;
    double max_cons = 0.0, max_vjump = 0.0;
    const int row = b * n_fx;
    double prev_end = (n_fx > 0) ? t_h[row] : 0.0;

    for (int i = 0; i < n_fx; ++i) {
        const int idx = row + i;
        if (!mask[idx]) continue;
        const double ti = t_h[idx];
        const double seg_end = (ti > prev_end) ? ti : prev_end;
        const double dur1 = fmax(fmin(seg_end, t_k) - prev_end, 0.0);
        const double dur2 = fmax(seg_end - fmax(prev_end, t_k), 0.0);
        const double gap = fmax(seg_end - prev_end, 0.0);

        for (int seg = 0; seg < 2; ++seg) {
            const double dur = (seg == 0) ? dur1 : dur2;
            if (dur <= 0.0) continue;
            const int repop = seg;
            const int steps = (int)ceil(dur / dt_sub);
            const double h = dur / (double)steps;
            const double h2 = 0.5 * h, h6 = h / 6.0;
            double cs = 0.0, cr = 0.0, ch = 0.0, cd = 0.0;
            for (int st = 0; st < steps; ++st) {
                double k1s, k1r, k1h, k1d, k2s, k2r, k2h, k2d;
                double k3s, k3r, k3h, k3d, k4s, k4r, k4h, k4d;
                double s_v, r_v, h_v, d_v, nt, ls, lr, kr_h;
                #define RHS_EVAL(KS, KR, KH, KD, SV, RV, HV, DV) \
                    s_v = (SV); r_v = (RV); h_v = (HV); d_v = (DV); \
                    nt = s_v + r_v + h_v; \
                    if (repop) { ls = lte * fmax(1.0 - nt * ik, 0.0); lr = pr * ls; } \
                    else { ls = 0.0; lr = 0.0; } \
                    kr_h = ltr * (1.0 + gs * fmax(1.0 - nt * in0, 0.0)) * h_v; \
                    KS = ls * s_v + omrr * kr_h; KR = lr * r_v + rr * kr_h; \
                    KH = -kr_h; KD = -ltc * d_v;
                RHS_EVAL(k1s, k1r, k1h, k1d, ns, nr, nh, nd)
                RHS_EVAL(k2s, k2r, k2h, k2d, ns+h2*k1s, nr+h2*k1r, nh+h2*k1h, nd+h2*k1d)
                RHS_EVAL(k3s, k3r, k3h, k3d, ns+h2*k2s, nr+h2*k2r, nh+h2*k2h, nd+h2*k2d)
                RHS_EVAL(k4s, k4r, k4h, k4d, ns+h*k3s, nr+h*k3r, nh+h*k3h, nd+h*k3d)
                #undef RHS_EVAL
                const double ds = h6 * (k1s + 2.0 * k2s + 2.0 * k3s + k4s) - cs;
                const double dr = h6 * (k1r + 2.0 * k2r + 2.0 * k3r + k4r) - cr;
                const double dh = h6 * (k1h + 2.0 * k2h + 2.0 * k3h + k4h) - ch;
                const double dd = h6 * (k1d + 2.0 * k2d + 2.0 * k3d + k4d) - cd;
                const double ns_n = fmax(ns + ds, 0.0), nr_n = fmax(nr + dr, 0.0);
                const double nh_n = fmax(nh + dh, 0.0), nd_n = fmax(nd + dd, 0.0);
                cs = (ns_n - ns) - ds; cr = (nr_n - nr) - dr;
                ch = (nh_n - nh) - dh; cd = (nd_n - nd) - dd;
                ns = ns_n; nr = nr_n; nh = nh_n; nd = nd_n;
            }
        }
        mt *= exp(-mu_t * gap);

        const double di = d_gy[idx];
        double slot_end = ti;
        if (di > 0.0) {
            const double tau_i = di / dr_h[idx];
            slot_end = ti + tau_i;
            const double tot_before = ns + nr + nh + nd;
            const double vol_before = v_stroma + kappa_vol * (ns + nr + nh + eta_d * nd);
            const double x = mu_t * tau_i;
            const double phi_x = (fabs(x) < 1e-4)
                ? (1.0 - 0.5*x + (x*x)/6.0 - (x*x*x)/24.0 + (x*x*x*x)/120.0)
                : (-expm1(-x) / x);
            const double g_x = (fabs(x) < 1e-4)
                ? (1.0 - x/3.0 + (x*x)/12.0 - (x*x*x)/60.0 + (x*x*x*x)/360.0)
                : (2.0 * (x + expm1(-x)) / (x * x));
            const double dq = g_x * (di * di) + 2.0 * di * phi_x * mt;
            const double ns_new = ns * exp(-(alpha_s * di + beta_s * dq));
            const double nr_new = nr * exp(-(a_r * di + b_r * dq));
            const double nh_new = nh * exp(-(a_h * di + b_h * dq));
            const double killed = (ns - ns_new) + (nr - nr_new) + (nh - nh_new);
            ns = ns_new; nr = nr_new; nh = nh_new; nd += killed;
            mt = mt * exp(-x) + di * phi_x;
            const double tot_after = ns + nr + nh + nd;
            const double vol_after = v_stroma + kappa_vol * (ns + nr + nh + eta_d * nd);
            const double cons = fabs(tot_after - tot_before) / fmax(tot_before, 1.0);
            const double vj = fabs(vol_after - vol_before);
            if (cons > max_cons) max_cons = cons;
            if (vj > max_vjump) max_vjump = vj;
        }
        if (slot_end > prev_end) prev_end = slot_end;
    }
    out_ns[b] = ns; out_nr[b] = nr; out_nh[b] = nh; out_nd[b] = nd; out_mt[b] = mt;
    out_cons[b] = max_cons; out_vjump[b] = max_vjump;
}
"""


def _find_nvrtc_and_cuda() -> tuple[ctypes.CDLL, ctypes.CDLL] | None:
    try:
        if sys.platform == "win32":
            tlib = Path(torch.__file__).parent / "lib"
            cands = [p for p in sorted(tlib.glob("nvrtc64_*.dll")) if ".alt." not in p.name]
            if not cands and "CUDA_PATH" in os.environ:
                cbin = Path(os.environ["CUDA_PATH"]) / "bin"
                cands = [p for p in sorted(cbin.glob("nvrtc64_*.dll")) if ".alt." not in p.name]
            if not cands:
                return None
            os.add_dll_directory(str(cands[0].parent))
            nvrtc = ctypes.CDLL(str(cands[0]))
            nvcuda = ctypes.CDLL("nvcuda.dll")
        else:
            tlib = Path(torch.__file__).parent / "lib"
            cands = sorted(tlib.glob("libnvrtc.so*"))
            if not cands:
                return None
            nvrtc = ctypes.CDLL(str(cands[0]))
            nvcuda = ctypes.CDLL("libcuda.so.1")
        return nvrtc, nvcuda
    except Exception:
        return None


@lru_cache(maxsize=4)
def _compile_fused_kernel(major: int, minor: int) -> tuple[ctypes.CDLL, ctypes.c_void_p] | None:
    libs = _find_nvrtc_and_cuda()
    if libs is None:
        return None
    nvrtc, nvcuda = libs
    prog = ctypes.c_void_p()
    src_b = _CUDA_SRC.encode("utf-8")
    if nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src_b, b"ode_fused.cu", 0, None, None) != 0:
        return None
    arch = f"--gpu-architecture=compute_{major}{minor}".encode()
    opts = (ctypes.c_char_p * 2)(arch, b"--fmad=false")
    if nvrtc.nvrtcCompileProgram(prog, 2, opts) != 0:
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        return None
    ptx_sz = ctypes.c_size_t()
    nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
    ptx = ctypes.create_string_buffer(ptx_sz.value)
    nvrtc.nvrtcGetPTX(prog, ptx)
    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
    _ = torch.zeros(1, device="cuda")
    mod, fn = ctypes.c_void_p(), ctypes.c_void_p()
    if nvcuda.cuModuleLoadData(ctypes.byref(mod), ptx) != 0:
        return None
    if nvcuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"hybrid_impulse_ode_f64") != 0:
        return None
    return nvcuda, fn


def is_fused_cuda_ode_available() -> bool:
    """Return True if CUDA is active and NVRTC compiled the fused FP64 kernel."""
    if not torch.cuda.is_available():
        return False
    maj, minr = torch.cuda.get_device_capability(0)
    return _compile_fused_kernel(maj, minr) is not None


def simulate_tumor_ode_fused_cuda(
    d_gy: Tensor,
    t_start_h: Tensor,
    dose_rate_gy_h: Tensor,
    kinetics: SiteKineticsParams | BatchedSiteKinetics,
    *,
    mask: Tensor | None = None,
    dt_sub: float = 0.25,
    n0_override: float | Tensor | None = None,
    record_trajectory: bool = False,
) -> TumorOdeResult:
    """Fused NVRTC FP64 CUDA tumour ODE with seamless fallback to simulate_tumor_ode_cuda."""
    if record_trajectory or not d_gy.is_cuda or d_gy.shape[0] == 0:
        return simulate_tumor_ode_cuda(
            d_gy, t_start_h, dose_rate_gy_h, kinetics,
            mask=mask, dt_sub=dt_sub, n0_override=n0_override,
        )
    if dt_sub <= 0.0 or not math.isfinite(dt_sub):
        raise ValueError(f"dt_sub must be finite and > 0, got {dt_sub}")
    maj, minr = torch.cuda.get_device_capability(d_gy.device)
    compiled = _compile_fused_kernel(maj, minr)
    if compiled is None:
        return simulate_tumor_ode_cuda(
            d_gy, t_start_h, dose_rate_gy_h, kinetics,
            mask=mask, dt_sub=dt_sub, n0_override=n0_override,
        )
    nvcuda, fn = compiled
    orig_dtype = d_gy.dtype
    with torch.inference_mode():
        d, t, dr, m, _ = validate_schedule_tensors(
            d_gy.to(torch.float64), t_start_h.to(torch.float64),
            dose_rate_gy_h.to(torch.float64), mask,
        )
        d, t, dr = d.contiguous(), t.contiguous(), dr.contiguous()
        m_u8 = m.to(torch.uint8).contiguous()
        b_sz, n_fx = d.shape
        dt, dev = torch.float64, d.device

        def bc(name: str, override: float | Tensor | None = None) -> Tensor:
            return _bcast(_kfield(kinetics, name) if override is None else override, b_sz, dt, dev)

        n0 = bc("n0_default", n0_override)
        if bool(torch.any((~torch.isfinite(n0)) | (n0 <= 0.0))):
            raise ValueError("Clonogen count N0 must be finite and > 0")
        v0, phi_st, eta_d = bc("v0_cc"), bc("phi_stroma"), bc("eta_d")
        alpha_s, rho_t, t_k = bc("alpha_s"), bc("rho_t_gy"), bc("t_k_h")
        kappa_r, oer_a, oer_b = bc("kappa_r"), bc("oer_alpha"), bc("oer_beta")
        mu_t, rr = math.log(2.0) / bc("t_half_t_h"), bc("rho_r")
        beta_s = alpha_s / rho_t
        p_all = torch.stack((
            1.0 / (bc("k_cap_mult") * n0), 1.0 / n0, math.log(2.0) / bc("t_eff_h"), bc("psi_r"),
            math.log(2.0) / bc("t_reox_h"), bc("gamma_shrink"), rr, 1.0 - rr,
            math.log(2.0) / bc("t_clear_h"), n0, bc("f_s0"), bc("f_r0"), bc("f_h0"),
            alpha_s, beta_s, kappa_r * alpha_s, (kappa_r**2) * beta_s,
            alpha_s / oer_a, beta_s / (oer_b**2), t_k, mu_t,
            phi_st * v0, ((1.0 - phi_st) * v0) / n0, eta_d,
        ), dim=0).contiguous()

        out_ns = torch.empty((b_sz,), dtype=dt, device=dev)
        out_nr = torch.empty((b_sz,), dtype=dt, device=dev)
        out_nh = torch.empty((b_sz,), dtype=dt, device=dev)
        out_nd = torch.empty((b_sz,), dtype=dt, device=dev)
        out_mt = torch.empty((b_sz,), dtype=dt, device=dev)
        out_cons = torch.empty((b_sz,), dtype=dt, device=dev)
        out_vjump = torch.empty((b_sz,), dtype=dt, device=dev)

        ptrs: list[Any] = [
            ctypes.c_void_p(x.data_ptr())
            for x in (d, t, dr, m_u8, p_all, out_ns, out_nr, out_nh, out_nd, out_mt,
                      out_cons, out_vjump)
        ]
        ptrs.extend([ctypes.c_int(b_sz), ctypes.c_int(n_fx), ctypes.c_double(dt_sub)])
        args = (ctypes.c_void_p * len(ptrs))(*(ctypes.addressof(v) for v in ptrs))
        block = 128
        grid = (b_sz + block - 1) // block
        stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        rc = nvcuda.cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, stream, args, None)
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel failed with code {rc}")

        n_surv = out_ns + out_nr + out_nh
        tcp = torch.exp(-n_surv)
        return TumorOdeResult(
            n_s=out_ns.to(orig_dtype), n_r=out_nr.to(orig_dtype),
            n_h=out_nh.to(orig_dtype), n_d=out_nd.to(orig_dtype),
            n_surv=n_surv.to(orig_dtype), tcp_eot=tcp.to(orig_dtype),
            m_t=out_mt.to(orig_dtype),
            max_mass_conservation_err=float(out_cons.max().item()),
            max_vol_jump=float(out_vjump.max().item()),
        )
