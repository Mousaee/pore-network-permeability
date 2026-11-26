#!/usr/bin/env python3
"""从三维气相掩膜预测扫描轴方向的渗透率，输出单位为 µm²。"""
import argparse
from dataclasses import dataclass
import json
from math import isfinite, log10
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi, sparse
from scipy.sparse.linalg import cg


@dataclass(frozen=True)
class Calibration:
    pitch_um: float
    max_correction_pitch_um: float
    a: float
    b: float
    c: float

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_bytes())
        return cls(**{k: data[k] for k in cls.__dataclass_fields__})

    def predict(self, base, pitch_um):
        if not isfinite(pitch_um) or pitch_um <= 0:
            raise ValueError('体素边长应为有限正数')
        if not isfinite(base) or base < 0:
            raise ValueError('渗透率初值应为有限非负数')
        if base == 0:
            return dict(base=0.0, direct=0.0, scale=0.0, corrected=0.0)
        x = log10(pitch_um / self.pitch_um)
        y = self.a + self.b * log10(base)
        scaled = 10.0 ** (y + 2.0 * (1.0 - self.b) * x)
        delta = self.c * x * x if self.pitch_um < pitch_um <= self.max_correction_pitch_um else 0.0
        return dict(base=base, direct=10.0 ** y, scale=scaled, corrected=scaled * 10.0 ** (-delta))


def fit(data):
    original = data['original']
    d0 = data['pitch_um']
    x, y = np.log10([(r['base'], r['ref']) for r in original]).T
    a, b = np.linalg.lstsq(np.column_stack((np.ones(x.size), x)), y, rcond=None)[0]
    e0 = {r['id']: float(a + b * u - v) for r, u, v in zip(original, x, y, strict=True)}
    rows = data['resampled']
    x = np.log10([r['pitch_um'] / d0 for r in rows])
    base, ref = np.log10([(r['base'], r['ref']) for r in rows]).T
    delta = a + b * base + 2.0 * (1.0 - b) * x - ref - [e0[r['id']] for r in rows]
    x2 = x**2
    c = max(0.0, float((x2 @ delta) / (x2 @ x2)))
    return Calibration(d0, data['max_correction_pitch_um'], float(a), float(b), c)


def resample_gas(gas, n):
    """按原体素索引分箱，气相占箱内至少一半时取气相。"""
    gas = np.asarray(gas, dtype=bool)
    width = gas.shape[0]
    if gas.shape != (width,) * 3 or not 2 <= n <= width:
        raise ValueError('重采样要求立方掩膜，且目标网格不大于输入网格')
    i = np.arange(width) * n // width
    cell = (i[:, None, None] * n**2 + i[None, :, None] * n + i[None, None, :]).ravel()
    total = np.bincount(cell, minlength=n**3)
    counts = np.bincount(cell, weights=gas.ravel(), minlength=n**3)
    return (2 * counts >= total).reshape(n, n, n)


def spanning_gas(gas):
    labels, _ = ndi.label(gas)
    spanning = np.intersect1d(labels[0], labels[-1])
    return np.isin(labels, spanning[spanning > 0])


def network_base(gas, pitch_um):
    gas = np.asarray(gas, dtype=bool)
    if gas.ndim != 3 or min(gas.shape) < 2 or len(set(gas.shape)) != 1:
        raise ValueError('气相掩膜应为三维立方数组，轴顺序为 z、y、x')
    if not isfinite(pitch_um) or pitch_um <= 0:
        raise ValueError('体素边长应为有限正数')
    mask = spanning_gas(gas)
    size = int(mask.sum())
    if size == 0:
        return 0.0

    index = np.full(mask.shape, -1, dtype=np.int32)
    index[mask] = np.arange(size)
    left, right = [], []
    for axis in range(3):
        view = np.moveaxis(index, axis, 0)
        a, b = view[:-1], view[1:]
        neighbor = (a >= 0) & (b >= 0)
        left.append(a[neighbor])
        right.append(b[neighbor])
    a, b = np.concatenate(left), np.concatenate(right)
    inlet, outlet = index[0][mask[0]], index[-1][mask[-1]]

    # 轴向端面开放，横向外侧为固体；端面导度对应半格距离。
    padded = np.pad(mask, ((0, 0), (1, 1), (1, 1)))
    weight = ndi.distance_transform_edt(padded)[:, 1:-1, 1:-1][mask]**2
    conductance = 2.0 * weight[a] * weight[b] / (weight[a] + weight[b])
    gin, gout = 2.0 * weight[inlet], 2.0 * weight[outlet]
    degree = (np.bincount(a, weights=conductance, minlength=size)
              + np.bincount(b, weights=conductance, minlength=size))
    degree[inlet] += gin
    degree[outlet] += gout
    nodes = np.arange(size)
    matrix = sparse.csr_matrix((np.r_[-conductance, -conductance, degree],
                                (np.r_[a, b, nodes], np.r_[b, a, nodes])), shape=(size, size))
    rhs = np.zeros(size)
    rhs[inlet] = gin
    z = (np.nonzero(mask)[0] + 0.5) / mask.shape[0]
    pressure, flag = cg(matrix, rhs, x0=1.0 - z, rtol=1e-10, atol=0.0, maxiter=2000,
                        M=sparse.diags(1.0 / degree, format='csr'))
    qin = float(np.dot(gin, 1.0 - pressure[inlet]))
    qout = float(np.dot(gout, pressure[outlet]))
    flow = (qin + qout) / 2.0
    residual = np.linalg.norm(matrix @ pressure - rhs) / np.linalg.norm(rhs)
    if flag or not flow > 0.0 or abs(qin - qout) / max(flow, 1e-30) > 1e-6 or residual > 2e-10:
        raise RuntimeError(f'压力网络求解未收敛：status={flag}, residual={residual:.3g}')
    return flow * pitch_um * pitch_um / gas.shape[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('gas', type=Path, help='布尔值或 0/1 三维 .npy 数组，轴顺序为 z、y、x')
    parser.add_argument('pitch_um', type=float, help='体素边长（µm）')
    parser.add_argument('--calibration', type=Path,
                        default=Path(__file__).resolve().parents[1] / 'data/calibration.json')
    args = parser.parse_args()
    gas = np.load(args.gas, allow_pickle=False)
    if not isinstance(gas, np.ndarray) or not np.all((gas == 0) | (gas == 1)):
        parser.error('输入须为三维 0/1 .npy 数组')
    result = Calibration.load(args.calibration).predict(network_base(gas, args.pitch_um), args.pitch_um)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
