# 含水合物砂样气相渗透率计算

配套 Shiheng Nie、Yunguang Yue 的论文《经两步校准的体素孔隙网络可预测含水合物砂样的气相渗透率》。仓库包含渗透率计算代码、正文三张图的绘图脚本、APS 算例和用于复算的数值记录。

## 运行

在 Linux 上使用 Python 3.12 和支持 C++17 的 `g++`。安装依赖后，以下命令使用仓库内数据，无需下载原始 CT。

```bash
python3 -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 code/results.py
python3 code/permeability.py examples/aps-cal-08.npy 3.45
g++ -std=c++17 -O3 -fPIC -shared code/lbm.cpp -o outputs/lbm.so
python3 code/lbm.py examples/aps-cal-08.npy 3.45 --library outputs/lbm.so
```

第一条计算命令由逐子体积记录重拟合校准系数，并在 `outputs/` 下写出表 1 和汇总统计。后续命令从 APS 掩膜重算预测和参照值；两者应分别约为 2.097273 和 2.385001 µm²，LBM 在 1920 步达到稳态。输入是按 z、y、x 排列的三维 0/1 NumPy 数组（1 为气相），流动方向为 z 轴。体素边长单位为 µm；预测结果中的 `corrected` 为正文报告值。

## 重绘正文图件

图 2（NaBr 校准与重采样残差）和图 3（尺度换算与残差校正）使用随包的 `data/calibration.json` 和 `data/validation.json`，无需下载 CT 扫描。安装 Matplotlib 后运行：

```bash
python3 -m pip install -r requirements.txt 'matplotlib==3.11.2'
mkdir -p outputs/figures
python3 code/plot_calibration.py --out outputs/figures/calibration.pdf
python3 code/plot_corrections.py --out outputs/figures/corrections.pdf
```

图 1（APS 和 DRP-122 的 CT 切片与三维贯通气相）使用随包的 APS 裁块。请从 [DRP-122 原档案](https://doi.org/10.17612/P7J08Q) 获取第4天的 [`sand_4d.raw` 灰度图像](https://web.corral.tacc.utexas.edu/digitalporousmedia/DRP-PPRD-122/Sandpack/X-ray%20uCT%20images%20after%204%20days%20of%20xenon%20hydrate%20growth%20in%20sand/sand_4d.raw) 和 [`pore_4d.raw` 分割图像](https://web.corral.tacc.utexas.edu/digitalporousmedia/DRP-PPRD-122/Sandpack/Segmented%20images%20after%204%20days%20of%20xenon%20hydrate%20growth%20in%20sand/pore_4d.raw)，放入 `raw-data/`。脚本按 `data/geometry.json` 裁取图中使用的切片和分割，并核对 SHA-256。

```bash
python3 -m pip install -r requirements-figures.txt
mkdir -p outputs/figures
python3 code/prepare_geometry.py \
  --drp-gray raw-data/sand_4d.raw --drp-labels raw-data/pore_4d.raw
VTK_DEFAULT_OPENGL_WINDOW=vtkEGLRenderWindow LIBGL_ALWAYS_SOFTWARE=1 \
  python3 code/plot_geometry.py --data-dir outputs/geometry-data --out outputs/figures/geometry.pdf
```

图 1 同时输出 PDF 和 420 dpi TIFF。若已有连续轴向裁段，可用 `--drp-gray-start-z` 和 `--drp-label-start-z` 分别指定首层的零基索引；灰度至少覆盖第96～351层，分割至少覆盖第192～255层。无显示器的 Linux 需要 EGL/OpenGL 运行库（Ubuntu：`libegl1`、`libegl-mesa0`、`libgl1`、`libgl1-mesa-dri`）；三维面板的像素可因图形库版本而略有差异。

## 数据

`data/` 保留 NaBr 与 SNOW2 的校准记录、逐子体积预测与参照值、实际计时记录。`validation.json` 同时记录窗口坐标、阈值和纳入状态，表 1 比较只采用稳态 LBM 参照值与四种预测值均为正的共同窗口。图 2、图 3 的数值输入来自同一组校准和验证记录。计时文件保存论文的原始测量，复算命令只汇总这些记录。

完整扫描从原始档案获取：[NaBr（DRP-274）](https://doi.org/10.17612/CP8P-7917)、[DRP-122](https://doi.org/10.17612/P7J08Q)、[APS（Figshare 第2版）](https://doi.org/10.6084/m9.figshare.19602493.v2)、[SLS（Zenodo 4580278）](https://doi.org/10.5281/zenodo.4580278)、[Zhang 砂样（Mendeley Data 第2版）](https://doi.org/10.17632/vc5cm7tg3c.2)。基线程序及其设置见论文方法；表 1 的核对使用已记录的基线输出。

`data/geometry_aps.npz` 的灰度切片和分割裁块以及 `examples/aps-cal-08.npy` 的气相掩膜，均取自 Mikhail Fokin 的 [APS 数据（第2版）](https://doi.org/10.6084/m9.figshare.19602493.v2)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 提供。灰度切片从 `raw_volume.tiff` 裁取，分割裁块从 `segmented_volume.tiff` 的零基坐标 `(64, 132, 836)` 裁取 64³ 体素；算例将该裁块内的标签 2 转为气相。以上裁块未作重采样，坐标见 `data/geometry.json`。该许可适用于这些 APS 数据；原创代码的许可由权利人确定。
