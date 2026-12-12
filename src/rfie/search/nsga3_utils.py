"""NSGA-III core utilities: Das-Dennis directions, vectorized sorting, niching, & HV."""

from __future__ import annotations

import itertools

import numpy as np
import torch


def das_dennis_directions(n_obj: int, p_div: int = 4) -> np.ndarray:
    """Generate exact Das-Dennis unit simplex reference directions [H, n_obj]."""
    combos = list(itertools.combinations_with_replacement(range(p_div + 1), n_obj - 1))
    dirs: list[list[float]] = []
    for c in combos:
        pts = (0, *c, p_div)
        row = [(pts[i + 1] - pts[i]) / float(p_div) for i in range(n_obj)]
        dirs.append(row)
    return np.asarray(dirs, dtype=np.float64)


def constrained_non_dominated_sort(objs: np.ndarray, cv: np.ndarray) -> list[list[int]]:
    """Vectorized Deb feasibility-first constrained non-dominated sort (minimize objs & cv)."""
    n = int(objs.shape[0])
    if n == 0:
        return []
    use_cuda = torch.cuda.is_available() and n >= 64
    dev = torch.device("cuda:0") if use_cuda else torch.device("cpu")
    o = torch.as_tensor(objs, dtype=torch.float64, device=dev)
    c = torch.as_tensor(cv, dtype=torch.float64, device=dev)
    feas = c <= 0.0
    le = (o[:, None, :] <= o[None, :, :]).all(dim=-1)
    lt = (o[:, None, :] < o[None, :, :]).any(dim=-1)
    both_feas = feas[:, None] & feas[None, :]
    both_inf = (~feas[:, None]) & (~feas[None, :])
    dom_t = (
        (feas[:, None] & (~feas[None, :]))
        | (both_inf & (c[:, None] < c[None, :]))
        | (both_feas & le & lt)
    )
    dom = dom_t.cpu().numpy()

    dom_count = dom.sum(axis=0).astype(np.int32)
    assigned = np.zeros(n, dtype=bool)
    fronts: list[list[int]] = []
    while True:
        cur = np.flatnonzero((dom_count == 0) & (~assigned))
        if cur.size == 0:
            break
        fronts.append(cur.tolist())
        assigned[cur] = True
        dom_count -= dom[cur].sum(axis=0).astype(np.int32)
    return fronts


def nsga3_select(
    objs: np.ndarray,
    cv: np.ndarray,
    ref_dirs: np.ndarray,
    pop_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Select `pop_size` indices via Deb's constrained NSGA-III reference niching."""
    fronts = constrained_non_dominated_sort(objs, cv)
    chosen: list[int] = []
    last_front: list[int] = []
    for f in fronts:
        if len(chosen) + len(f) <= pop_size:
            chosen.extend(f)
        else:
            last_front = f
            break
    if len(chosen) == pop_size or not last_front:
        return np.asarray(chosen[:pop_size], dtype=np.int64)

    pool = np.asarray(chosen + last_front, dtype=np.int64)
    p_objs = objs[pool]
    ideal = np.min(p_objs, axis=0)
    shifted = p_objs - ideal[None, :]
    nadir = np.maximum(np.max(shifted, axis=0), 1e-12)
    norm_objs = shifted / nadir[None, :]

    ref_norms = np.maximum(np.linalg.norm(ref_dirs, axis=1, keepdims=True), 1e-12)
    u_dirs = ref_dirs / ref_norms
    proj = norm_objs @ u_dirs.T
    norm_sq = np.sum(norm_objs ** 2, axis=1, keepdims=True)
    perp_sq = np.maximum(0.0, norm_sq - proj ** 2)
    nearest_ref = np.argmin(perp_sq, axis=1)
    nearest_dist = perp_sq[np.arange(pool.shape[0]), nearest_ref]

    n_chosen = len(chosen)
    niche_counts = np.bincount(nearest_ref[:n_chosen], minlength=ref_dirs.shape[0]).astype(np.int32)

    rem_local = list(range(n_chosen, pool.shape[0]))
    selected_last: list[int] = []
    need = pop_size - n_chosen
    while len(selected_last) < need and rem_local:
        avail_refs = {int(nearest_ref[k]) for k in rem_local}
        min_cnt = min(int(niche_counts[r]) for r in avail_refs)
        cand_refs = [r for r in avail_refs if int(niche_counts[r]) == min_cnt]
        r_pick = int(cand_refs[int(rng.integers(0, len(cand_refs)))])
        cands = [k for k in rem_local if int(nearest_ref[k]) == r_pick]
        if min_cnt == 0:
            pick_k = min(cands, key=lambda k: float(nearest_dist[k]))
        else:
            pick_k = int(cands[int(rng.integers(0, len(cands)))])
        selected_last.append(int(pool[pick_k]))
        niche_counts[r_pick] += 1
        rem_local.remove(pick_k)
    return np.asarray(chosen + selected_last, dtype=np.int64)


def approx_normalized_hypervolume(
    objs: np.ndarray, cv: np.ndarray, *, n_samples: int = 2048
) -> float:
    """Vectorized Monte Carlo normalized hypervolume over feasible solutions in fixed box."""
    feas = cv <= 0.0
    if not np.any(feas):
        return 0.0
    f_objs = objs[feas]
    m = f_objs.shape[1]
    lo = np.zeros(m, dtype=np.float64)
    hi = np.ones(m, dtype=np.float64)
    lo[0], hi[0] = -10.0, 12.0
    lo[-1], hi[-1] = 0.0, 56.0
    norm = np.clip((f_objs - lo[None, :]) / (hi[None, :] - lo[None, :]), 0.0, 1.0)
    rng = np.random.default_rng(12345)
    pts = rng.uniform(0.0, 1.0, size=(n_samples, m))
    if torch.cuda.is_available() and norm.shape[0] >= 32:
        dev = torch.device("cuda:0")
        n_t = torch.as_tensor(norm, dtype=torch.float32, device=dev)
        p_t = torch.as_tensor(pts, dtype=torch.float32, device=dev)
        dom = (n_t[:, None, :] <= p_t[None, :, :]).all(dim=-1).any(dim=0)
        return float(dom.float().mean().item())
    dom_np = np.any(np.all(norm[:, None, :] <= pts[None, :, :], axis=2), axis=0)
    return float(np.mean(dom_np))
