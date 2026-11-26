#!/usr/bin/env python3
"""用随包的 APS 裁块和 DRP-122 原档案生成图 1 的输入。"""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from permeability import spanning_gas
from results import read_json

DATA = Path(__file__).resolve().parents[1] / 'data'
DRP_SHAPE = (1363, 303, 303)


def drp_volume(path, dtype, start_z):
    dtype = np.dtype(dtype)
    plane_bytes = DRP_SHAPE[1] * DRP_SHAPE[2] * dtype.itemsize
    planes, remainder = divmod(path.stat().st_size, plane_bytes)
    if remainder or not 0 <= start_z < start_z + planes <= DRP_SHAPE[0]:
        raise ValueError(f'{path} 的大小或起始层与 DRP-122 不符')
    return np.memmap(path, dtype=dtype, mode='r', shape=(planes, *DRP_SHAPE[1:]))


def drp_crops(meta, gray, labels, gray_start_z, label_start_z):
    z, y, x = meta['origin_zyx']
    zo, xo = meta['overview_origin_zx']
    n, frame = 64, 256
    gray_z, label_z = zo - gray_start_z, z - label_start_z
    if not (0 <= gray_z <= gray.shape[0] - frame and 0 <= label_z <= labels.shape[0] - n):
        raise ValueError('DRP-122 灰度数据须覆盖第 96–351 层，分割数据须覆盖第 192–255 层（从 0 计数）')
    overview = gray[gray_z:gray_z + frame, meta['slice_index_y'], xo:xo + frame]
    window = labels[label_z:label_z + n, y:y + n, x:x + n]
    return np.ascontiguousarray(overview, dtype=np.uint16), np.ascontiguousarray(window)


def verify_crops(meta, gray, labels):
    if (gray.shape != (256, 256) or gray.dtype.name != meta['gray_dtype']
            or labels.shape != (64, 64, 64) or labels.dtype != np.uint8):
        raise ValueError(f"{meta['dataset']} 的绘图输入尺寸或类型不符")
    gas = labels == meta['gas_label']
    gray_bytes = np.ascontiguousarray(gray, dtype=gray.dtype.newbyteorder('<')).tobytes()
    if (sha256(gray_bytes).hexdigest() != meta['gray_slice_sha256']
            or sha256(gas.astype('u1').tobytes()).hexdigest() != meta['mask_sha256']
            or spanning_gas(gas).sum() != meta['spanning_voxels']):
        raise ValueError(f"{meta['dataset']} 的灰度切片或气相掩膜与论文记录不符")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--drp-gray', type=Path, required=True, help='第 4 天 sand_4d.raw 或连续轴向裁段')
    parser.add_argument('--drp-labels', type=Path, required=True, help='第 4 天 pore_4d.raw 或连续轴向裁段')
    parser.add_argument('--drp-gray-start-z', type=int, default=0, help='灰度裁段首层的零基索引')
    parser.add_argument('--drp-label-start-z', type=int, default=0, help='分割裁段首层的零基索引')
    parser.add_argument('--out-dir', type=Path, default=Path('outputs/geometry-data'))
    args = parser.parse_args()

    metadata = read_json(DATA / 'geometry.json')
    with np.load(DATA / 'geometry_aps.npz', allow_pickle=False) as archive:
        aps_gray, aps_labels = archive['aps_gray'], archive['aps_labels']
    drp_gray, drp_labels = drp_crops(
        metadata['drp122'], drp_volume(args.drp_gray, '>u2', args.drp_gray_start_z),
        drp_volume(args.drp_labels, 'u1', args.drp_label_start_z),
        args.drp_gray_start_z, args.drp_label_start_z)
    verify_crops(metadata['aps'], aps_gray, aps_labels)
    verify_crops(metadata['drp122'], drp_gray, drp_labels)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / 'geometry.json').write_bytes((DATA / 'geometry.json').read_bytes())
    np.savez_compressed(args.out_dir / 'geometry.npz', aps_gray=aps_gray, aps_labels=aps_labels,
                        drp122_gray=drp_gray, drp122_labels=drp_labels)
    print(f'图 1 输入已与论文记录核对：{args.out_dir}')


if __name__ == '__main__':
    main()
