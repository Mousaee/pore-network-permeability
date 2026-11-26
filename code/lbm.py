#!/usr/bin/env python3
"""在三维气相掩膜上计算稳态格子玻尔兹曼参照渗透率。"""
import argparse
import ctypes as ct
import json
from math import isfinite
from pathlib import Path

import numpy as np

from permeability import spanning_gas


def solve(gas, pitch_um, library, max_steps=14400):
    gas = np.asarray(gas)
    if gas.ndim != 3 or min(gas.shape) < 2 or len(set(gas.shape)) != 1:
        raise ValueError('气相掩膜须为三维立方数组')
    if not np.isin(gas, (0, 1)).all() or not isfinite(pitch_um) or pitch_um <= 0:
        raise ValueError('气相掩膜只含 0 和 1，体素边长须为有限正值')
    if max_steps < 120:
        raise ValueError('计算步数上限须至少为 120')
    mask = np.ascontiguousarray(spanning_gas(gas), dtype=np.uint8)
    if not mask.any():
        return {'permeability_um2': 0.0, 'converged': True, 'steps': 0,
                'section_imbalance': 0.0, 'flux_drift': 0.0}

    solver = ct.CDLL(str(Path(library).resolve())).run_lbm
    doubles = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags='C_CONTIGUOUS')
    solver.argtypes = [ct.POINTER(ct.c_uint8), ct.c_int, ct.c_int, ct.c_int,
                       ct.c_int, ct.c_int, ct.c_int, ct.c_double, ct.c_double, doubles, doubles]
    solver.restype = ct.c_int
    values = np.zeros(6)
    sections = np.zeros(mask.shape[0] + 1)
    status = solver(mask.ctypes.data_as(ct.POINTER(ct.c_uint8)), *mask.shape,
                    0, 120, max_steps, 3e-5, 2e-4, values, sections)
    if status or not np.isfinite(values).all() or not np.isfinite(sections).all():
        raise RuntimeError(f'格子玻尔兹曼求解器返回状态码 {status}')
    k, imbalance, drift, steps, converged, _ = values
    return {'permeability_um2': float(k * pitch_um**2) if converged else None,
            'converged': bool(converged), 'steps': int(steps),
            'section_imbalance': float(imbalance), 'flux_drift': float(drift)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('gas', type=Path, help='0/1 三维 .npy 数组，轴顺序为 z、y、x')
    parser.add_argument('pitch_um', type=float, help='体素边长（µm）')
    parser.add_argument('--library', type=Path, default=Path(__file__).with_name('lbm.so'))
    parser.add_argument('--max-steps', type=int, default=14400)
    args = parser.parse_args()
    gas = np.load(args.gas, allow_pickle=False)
    print(json.dumps(solve(gas, args.pitch_um, args.library, args.max_steps), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
