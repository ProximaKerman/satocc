# satocc — 卫星凌日 / 凌月带与过境预报

给定一颗人造卫星（ISS、中国空间站、Hubble，或任意 TLE / CCSDS-OEM 目标）和日期，
计算**地球上哪些地方能看到它从月球或太阳面前经过**，并给出观测点的过境、天空轨迹、
地形遮挡与 3D 轨道。

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![Windows portable](https://img.shields.io/badge/Windows-portable%20EXE-2f6fd0.svg)](https://github.com/ProximaKerman/satocc/releases/latest)

> 独立几何预报工具，非官方预报。时刻误差主要来自 TLE 轨道本身（约 1–3 km → 0.1–0.3 s）。

![一键计算与各标签页进度](docs/images/gui-progress.png)

## 能做什么

- **全球凌带图**：算出月球/太阳被卫星遮挡的窄带（通常宽 3–20 km、长数千公里），
  支持平移缩放、地图单击选点、KML/GeoJSON/CSV/PNG 导出；
- **局部凌带图**：以观测点为中心、5–200 km 半径，底图为卫星影像 + 城市路网
  （首次联网缓存，离线回退 SRTM 晕渲）；
- **过境预报**：给定经纬度列出全部过境（升起/最高/落下、最大高度、距离、可见性），
  「最低高度角」只用于筛选展示哪些过境，轨迹仍绘制完整地平到地平；
- **天空轨迹 / 全景图**：高度角–方位角轨迹、低空地形、真实星表天幕、事件表与
  观测判据；有凌事件时给出**凌越局部放大图**（真实天平动月面或当天 SDO/HMI 日面、
  入凌/凌越中心/出凌时刻、可选的显示取向：地平/天球/镜像）；
- **地形图**：站点周边 DEM 晕渲、天空线、出现方位扇区、地形仰角剖面；
- **3D 轨道 / 2D 星下点轨迹**：不透明 NASA Blue Marble 地球、实时遮挡、ECI/ECEF、
  时间播放与动画导出；
- **一键计算**：左侧「一键计算  (Ctrl+B)」一次算完轨道、凌带、过境、地形图；
  每项完成立即显示，底部显示整套总进度，各页绘图区显示单项进度；
- **常用观测点**：保存/删除常用站点；**可用预报时段**检测：TLE 按历元 ±7 天，
  本地/官方 OEM 按文件覆盖时段，超出范围会拒绝或自动裁剪；
- **Windows 免安装便携版**：无需安装 Python，解压即用。

## 截图

| | |
|---|---|
| ![局部凌带图：卫星影像 + 路网](docs/images/local-band-map.png) | ![3D 轨道](docs/images/orbit-3d.png) |
| ![天空全景图](docs/images/sky-panorama.png) | ![地形图](docs/images/terrain-view.png) |

### 凌越局部放大图

默认地平坐标（天顶朝上）；若你的实拍/望远镜是北天极朝上或经正像镜，可在 GUI
「局部图取向」中切换为天球坐标或镜像。

| 地平坐标（默认） | 天球坐标（北天极朝上） |
|---|---|
| ![地平坐标凌越放大](docs/images/occultation-zoom.png) | ![天球坐标凌越放大](docs/images/occultation-zoom-celestial.png) |

## 下载

- **Windows 10/11 x64 免安装版**：见
  [Releases](https://github.com/ProximaKerman/satocc/releases/latest)
  中的 `satocc-<version>-win64-portable.zip`；
  解压后双击 `启动图形界面.bat`，不需要安装 Python。
- 首次运行 Windows 可能提示“未知发布者”（未做代码签名），点“更多信息 → 仍要运行”。
- 便携版首次使用 DEM 地形、官方 OEM 星历、局部卫星影像时需要联网下载；
  之后缓存在程序目录，可离线使用。

## 从源码安装

```bash
git clone https://github.com/ProximaKerman/satocc.git
cd satocc
python -m pip install -r requirements.txt      # 或 pip install -e .
```

要求 Python ≥ 3.10。首次运行会把 JPL DE421 星历（来自 `skyfield-data`）和 IERS
`finals2000A.all`（来自 `astropy-iers-data`）复制到 `./data/`。

## 快速开始

### 图形界面（推荐）

```bash
python -m satocc gui
```

默认已填好 ISS + 北京 + 示例日期：

1. 点左侧 **「一键计算  (Ctrl+B)」** → 轨道、凌带图、天空轨迹、地形图整套出图；
2. 修改坐标/日期，再点一次即可整套重出；
3. 「凌带图」页的「显示」可切到「局部凌带图（观测点附近）」；
4. 有凌事件时，在「天空轨迹」页选择「凌越局部放大」；
5. 「常用点」可保存/删除常用观测点。

### 命令行

```bash
# ISS 某天全球凌月带（UTC+8）
python -m satocc band --norad 25544 --body moon --day 2026-11-25 --utc-offset 8 \
       --out out/iss_moon --data-dir data

# 本地过境 + 天空轨迹 / 全景图
python -m satocc passes --norad 25544 --lat 39.9042 --lon 116.4074 \
       --site-name 北京 --day 2026-11-25 --utc-offset 8 --tz 8 --terrain \
       --sky each --figure panorama --out out/passes_beijing --data-dir data

# 中国空间站（CSS）官方 OEM
python -m satocc fetch --oem css
python -m satocc band --oem-source css --body moon --day 2026-11-25 \
       --utc-offset 8 --out out/css_moon --data-dir data

# 3D 完整轨道 + 2D 星下点轨迹
python -m satocc orbit --norad 25544 --day 2026-11-26 --utc-offset 8 --tz 8 \
       --orbits 1.5 --out out/orbit --data-dir data

# 环境自检
python -m satocc doctor
```

完整的 CLI 参数见 `python -m satocc --help` 与
[`docs/method.md`](docs/method.md)。

## 精度

| 误差来源 | 对凌带的影响 |
|---|---|
| TLE/SGP4 轨道（历元后 1–2 天） | 横向约 **0.2–0.7 km**（对 NASA OEM 实测），计时 0.3–1.4 s |
| 几何 / 参考系 / 光行时 | < 1 m（独立视位置校验残差 < 0.15″） |
| JPL DE421 vs DE440 月球 | < 0.1 m |
| 未加 IERS 极移 | 最大约 10 m（本程序已包含极移） |

**计算本身是米级，输入星历是公里级。** 临近事件请重新拉取 TLE，并引用约
±1–2 km 的横向不确定度。

## 数据来源

| 数据 | 来源 | 说明 |
|---|---|---|
| TLE | CelesTrak GP API | 公开接口，限速；本地缓存 |
| ISS / CSS 精密星历 | NASA/JSC、CMSEO/BACC OEM | 可选；按需联网下载 |
| 行星星历 | JPL DE421 / DE440 | `skyfield-data` 或自备 |
| 地球定向 | IERS `finals2000A.all` | 含极移 |
| 地形 | SRTM 1″（Mapzen skadi） | 按需下载，不随仓库分发 |
| 陆地 | Natural Earth 1:110m | 公有领域 |
| 亮星 | Yale BSC5 | 天文数据中心目录 |
| 月面 / 日面 | NASA 派生月图 / SDO/HMI | 公有领域 |
| 底图瓦片 | OpenTopoMap / OpenStreetMap | CC-BY-SA / ODbL，按需缓存 |

更完整的公开数据源与使用条款见 [`docs/data_sources.md`](docs/data_sources.md)。
仓库不包含缓存的星历、DEM、地图瓦片等大文件；它们由程序在首次使用时下载。

## 开发与测试

```bash
python -m pytest tests -q          # 290 项测试
python scripts/gui_smoke.py        # 真实 Tkinter 窗口冒烟测试（需要本机数据缓存）
```

测试覆盖 WGS84 几何与光线/椭球求交、合成轨道下的凌带引擎、TLE/OEM 解析、
GeoJSON/KML/CSV 输出（含反经线）、地形遮挡（海洋/缺失瓦片/反经线）、过境与凌事件
检测、全景图组件、3D 轨道与 GUI。部分需要本地星历/瓦片缓存的集成测试在缺少数据时
会自动跳过。

## 打包 Windows 便携版

```bash
python packaging/make_bundle.py
```

输出在 `dist/satocc-<version>-win64-portable/` 与同名 `.zip`；需要本机安装
PyInstaller，并准备好 `packaging/data_portable/`（`make_bundle.py` 会从 `data/`
暂存公开数据）。

## 已知限制

- 独立几何预报，**不是官方预报**；不可用于发射、避碰等安全关键决策；
- 精度受 TLE 龄期限制；OEM 星历更准，但覆盖时段有限；
- Windows 便携版未做代码签名，SmartScreen 可能提示；
- 地形、官方 OEM、局部卫星底图首次使用需联网；
- 高分屏缩放、深色主题等桌面适配仍在完善。

## License

[MIT](LICENSE)。欢迎 issue / PR。地图瓦片、星历等第三方数据的使用请遵守各自条款。

---

## English summary

`satocc` is an MIT-licensed Python tool that computes **where on Earth a satellite is
seen transiting the Moon or the Sun**, plus local pass forecasts, sky panoramas,
terrain-horizon charts and 3D orbits. It uses CelesTrak TLEs or NASA/JSC CCSDS-OEM
ephemerides, JPL DE421/DE440, IERS polar motion, SRTM 1″ terrain and real lunar/solar
imagery. A Windows portable build is attached to the Releases page.

```bash
pip install -r requirements.txt
python -m satocc gui
python -m satocc band --norad 25544 --body moon --day 2026-11-25 --utc-offset 8 \
       --out out/iss_moon
```

Not an official prediction service; use with the stated TLE-dependent uncertainty.
