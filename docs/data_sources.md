# 公开数据源调研（2026-11-25 实测）

本文件记录本项目使用的公开、可机读数据源，以及 2026-11-25 在本次会话机器上
实测的可用性。标注：✅ 实测可访问并核对内容；⚠️ 文档存在但本机不可达/未复核；
❌ 失效。

## 1. 卫星轨道：CelesTrak GP（首选，免注册）

* 文档：<https://celestrak.org/NORAD/documentation/gp-data-formats.php>（2026-06-23 更新）
* 使用政策：<https://celestrak.org/usage-policy.php>（2026-11-16 更新）
* 接口：

```
https://celestrak.org/NORAD/elements/gp.php?CATNR=25544&FORMAT=TLE
https://celestrak.org/NORAD/elements/gp.php?GROUP=stations&FORMAT=CSV
https://celestrak.org/NORAD/elements/gp.php?INTDES=1998-067A&FORMAT=TLE
```

  `FORMAT` ∈ `TLE|3LE|2LE|XML|KVN|JSON|JSON-PRETTY|CSV`（2026-05-09 起默认 CSV）。
* 重要 ID（本日实测）：**ISS (ZARYA) = 25544**，**CSS (TIANHE) = 48274**。
  注意 CSS 的对接舱段（WENTIAN 53239、MENGTIAN 54216、TIANZHOU-10 69049、
  SHENZHOU-23 69180）在 CelesTrak 上与 Tianhe **共享同一组根数**（同一历元、
  同一角度），不要当成独立目标重复计算。
* 更新节奏：GP 数据上游 18 SDS 每天只更新 2–3 次（CelesTrak 每 2 小时轮询一次），
  所以"刚下载"的 TLE 也可能已历元数小时。政策要求客户端：gzip、每 2 小时最多
  一次、2 小时内 50 个 3xx/4xx 会被防火墙拉黑、>100 MB/天也会被拉黑。
* 实测：03:21 UTC 成功取得 ISS TLE（历元 2026-11-24T21:07:39Z，约 6.2 h 前）；
  此后本机 IP 被限速/阻断（同一时刻本会话的调研子代理也访问过该站并产生 2 次
  404），到 03:26 UTC 起全部超时。**这正是"必须本地缓存 + 镜像回退"的原因**。
* 数据再分发：CelesTrak 政策本身是速率/礼仪政策，没有明文禁止再分发；但其
  上游 Space-Track 的用户协议（10 USC 2274(c)(2)）禁止未经许可转发数据。
  因此本工具**不打包、不再分发轨道数据**，运行时在线获取并本地缓存。

### 备用 TLE 源（CelesTrak 不可达时，本工具已实现）

| 源 | 端点 | 实测 |
|---|---|---|
| TLE API | <https://tle.ivanstanojevic.me/api/tle/25544> | ✅ 200，但历元较旧（2026-11-23T21:54Z） |
| WhereTheISS.at | <https://api.wheretheiss.at/v1/satellites/25544/tles?format=text> | ✅ 200（仅 ISS） |

## 2. 高精度 ISS 星历：NASA/JSC OEM

* 文本 OEM（CCSDS 2.0）：
  <https://nasa-public-data.s3.amazonaws.com/iss-coords/current/ISS_OEM/ISS.OEM_J2K_EPH.txt> ✅
* XML：同目录 `ISS.OEM_J2K_EPH.xml` ✅
* 内容（实测 2026-11-25）：717,574 B；`ORIGINATOR = NASA/JSC/FOD/TOPO`；
  `REF_FRAME = EME2000`；`TIME_SYSTEM = UTC`；**4 分钟步长**（机动期间 2 s）；
  `START 2026-11-23T12:00` → `STOP 2026-12-08T12:00`（15 天）；位置 km、速度 km/s。
* 更新：**约每周 2–3 次**（NASA 说明：大气阻力使预报误差积累，TOPO 每周更新
  约三次）。本次实测 `CREATION_DATE = 2026-11-23T18:47:15`，即事件前约 1.5 天。
* 无公开的数值精度指标；官方描述是"best estimated real-time trajectory"。
* 数据为美国政府公有领域（data.gov DCAT 记录 `nasa-iss-data_2021-02-06`）。

## 2b. 中国空间站官方 OEM 星历（v0.5.2 新增）

* 发布方：**中国载人航天工程办公室（CMSEO）**，星历由**北京航天飞行控制中心（BACC）**
  生成；2022-02-12 起官网每日发布 TLE 轨道根数，**2023-09-01 起改为发布 OEM 轨道数据**。
* 页面：<https://www.cmse.gov.cn/gfgg/zgkjzgdcs/>（"官方公告 → 中国空间站轨道参数"），
  通常在**每周一、三、五**更新，页面给出当次 `CSS_OEM_<YYYYMMDDhhmmss>_0001.zip`
  的普通链接（按月份子目录存放，如 `./202611/W020261125665482019324.zip`）。
* 压缩包内为单个 `CSS_OEM_<timestamp>_0001.dat`，即 **CCSDS-OEM 2.0** 文本：
  `ORIGINATOR = BACC`、`OBJECT_NAME = KJZ`、`OBJECT_ID = CSS`、
  `REF_FRAME = EME2000`、`TIME_SYSTEM = UTC`，位置/速度单位 km、km/s，
  **4 分钟一条状态矢量，覆盖发布后 7 天**（实测 2026-11-25 版本：
  360 870 B、2 521 条，覆盖 2026-11-25T06:00 → 2026-12-02T06:00 UTC）。
* 本工具的用法（与 NASA/JSC ISS OEM 完全同构）：
  * CLI：`satocc fetch --oem css` 下载/缓存到 `data/CSS.OEM.dat`（旁边写
    `CSS.OEM.dat.json` 记录来源 URL、抓取时间、创建日期与覆盖区间）；
    `satocc band/local/passes --oem-source css ...` 自动下载（缓存超过 24 h 才重新
    检查页面，`--refresh` 强制）后直接用这份星历计算；
  * GUI："星历来源"下拉框选 **官方 OEM：中国空间站（CMSEO）**，点 ② 时自动下载；
    也可选"本地 OEM 文件…"载入自己保存的 `.dat/.txt/.oem`；
  * 若页面不可达但有缓存 → 继续用缓存（日志会标注"离线缓存"）；完全没有缓存才报错。
* **时间窗裁剪**：OEM 只覆盖发布后的固定天数，请求窗口超出时工具会**自动收窄到
  覆盖区间**并在日志/命令行给出提示（`workflow.clip_window`）；OEM 与 TLE 混用同一
  套几何计算，无需改其它参数。
* 与 CelesTrak TLE 的实测对比（2026-11-25 的 CSS 凌月带，取 OEM 覆盖窗口的 6 条完整带）：

  | 指标 | 中位 | 95% | 最大 |
  |---|---|---|---|
  | 带中心线横向平移 | 3.29 km | 4.35 km | 4.72 km |
  | 起点时刻差 | 0 s | 1 s | 1 s |
  | 带宽差 | +2.0 m | 3.0 m | 3.0 m |

  （TLE 历元为 2026-11-24T10:05Z，事件在约 1 天后，3–5 km 的横向差正是 SGP4
  外推一天量级的预期误差；官方 OEM 作为"真值"时，TLE 预报在这个量级上。）
* 使用与再分发：CMSEO 明示公开发布 OEM "供各航天实体参考使用"；本工具**只在运行时
  下载并缓存到本地**，不打包、不再分发该数据（便携版里也不含它，首次使用需联网）。

## 3. 精密天体星历

| 源 | 状态 | 说明 |
|---|---|---|
| JPL DE440s / DE440 / DE441 | ⚠️ 本机不可达（ssd.jpl.nasa.gov、naif.jpl.nasa.gov 全部超时） | `de440s.bsp` 32 MB，1849–2150；DE440 月球由 LLR 测定，DE440 与 DE441 的月球轨道差 < 2 m（1970–2020） |
| `skyfield-data` 内置 DE421 | ✅ 本机可用 | 1900–2050，17 MB；本工具默认使用 |
| JPL Horizons API | ⚠️ 本机不可达 | `COMMAND='301'` 月球、`'10'` 太阳 |
| IMCCE INPOP21a | ✅ <https://ftp.imcce.fr/pub/ephem/planets/inpop21a/>（24.2 MB SPICE kernel） | 可作为 DE440s 的可达替代 |

月球位置误差的量级：DE421 与 DE440 的月球位置差约数米 → 角误差 < 0.02″ →
对凌带位置影响 < 0.1 m，**远小于 TLE 误差**，因此 DE421 完全够用。

## 4. 地球定向（IERS）

* `finals2000A.all`：<https://datacenter.iers.org/data/9/finals2000A.all> ⚠️ 本机 DNS 超时；
  <https://maia.usno.navy.mil/ser7/finals2000A.all> ⚠️ 同样不可达。
* ✅ 本机可用：`astropy-iers-data` pip 包内置的 `finals2000A.all`
  （实测覆盖 1973-01-02 … 2028-01-08，含极移 x/y、UT1−UTC、dX/dY）。
* ✅ IERS 官网 C04 序列：<https://hpiers.obspm.fr/iers/eop/eopc04/eopc04_IAU2000.62-now>
* ✅ 闰秒：<https://hpiers.obspm.fr/iers/bul/bulc/Leap_Second.dat>（TAI−UTC = 37 s，
  2026-11-25 有效）。

**极移必须显式加载**（见 `docs/method.md` §4）：Skyfield 默认 timescale 只有
UT1−UTC；缺极移会让地固系倾斜 0.1–0.33″，地表 ~10 m，超过凌带宽度量级。

## 5. 其它轨道源

| 源 | 说明 |
|---|---|
| Space-Track.org | 需要账号（人工注册审批），API key + cookie；GP 类查询限 1 次/小时；用户协议禁止再分发。建议作为"自带账号"的可选源 |
| 对地静止/其它 TLE 组 | CelesTrak `GROUP=stations / active / geo / weather / science …` |
| ILRS CPF | <https://edc.dgfi.tum.de/pub/slr/cpf_predicts_v2/current/> ✅ 匿名可列目录，但**不含 ISS**（只有 SLR 卫星） |
| 空间站官方"过境预报" | NASA Spot the Station 的 sightings XML 是城市可见性预报，不含星历，不能用于带计算 |

## 5b. 全景天空图用到的公开底图 / 星表（v0.3 新增，均已实测）

| 用途 | 源 | 许可 / 备注 |
|---|---|---|
| 夜间恒星背景 | Yale Bright Star Catalogue 5th（BSC5 ASCII）<http://tdc-www.harvard.edu/catalogs/ybsc5.gz> ✅ 574 kB，9 110 颗 V≤6.5 亮星 | ADC CD-ROM 目录，可自由使用；一次下载，本地缓存 `data/stars/bsc5.npz` |
| 站点地形小图 | OpenTopoMap <https://tile.opentopomap.org/{z}/{x}/{y}.png> ✅ 实测可取 | © OpenStreetMap contributors, SRTM；© OpenTopoMap (CC-BY-SA)；图上已署名 |
| 地形小图备用 | OpenStreetMap 标准瓦片 <https://tile.openstreetmap.org/> ✅ | © OpenStreetMap contributors (ODbL) |
| 月面底图 | three.js 示例纹理 <https://threejs.org/examples/textures/planets/moon_1024.jpg> ✅ 1024×512 等距圆柱月图（源自 NASA 月面图） | 仅作可视化底图；真实天平动/取向由 IAU 2015 月球自转模型算出后重投影 |
| 日面底图 | SDO/HMI 彩色日面浏览图 <https://sdo.gsfc.nasa.gov/assets/img/browse/YYYY/MM/DD/YYYYMMDD_000000_1024_HMIIC.jpg> ✅ 当日图像可取（另有 latest 备用） | NASA SDO 公开数据（公有领域） |

> 注：以上底图/星表缺失或网络不可达时，对应面板自动降级（无恒星 / 无底图 / 无小图），
> 全景图其余部分仍可正常生成。

## 5c. 地形高程数据（DEM）：候选源与精度对比（v0.5 新增）

`satocc/terrain.py` 用 DEM 计算站点地形地平线（遮挡）。有两个数据源可选：

| 源 | 端点 / 获取方式 | 分辨率与实测 | 许可 |
|---|---|---|---|
| **SRTM 1″（默认，Mapzen skadi）** | `https://s3.amazonaws.com/elevation-tiles-prod/skadi/{N|S}{DD}/{tile}.hgt.gz` ✅ | 30 m（1″）全球 56°S–60°N；每块 1°×1° 约 6 MB；实测北京站点计算 0.3 s | 公有领域（NASA/USGS SRTM），Mapzen 镜像 |
| **AWS Terrain Tiles（terrarium）** | `https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png` ✅ | 256×256 PNG（高程 = R·256+G+B/256−32768）；z13 约 19 m/px、z14 约 10 m/px（赤道）；底层数据：**美国 3DEP 10 m**、多数其他地区 SRTM 30 m；`--dem-source terrarium --dem-zoom 13` | 公开 S3，无 key；数据来自 USGS/NASA/AWS Open Data |
| Copernicus DEM GLO-30 | `https://copernicus-dem-30m.s3.amazonaws.com/...` ⚠️ 可取但为 ~50 MB/1° COG GeoTIFF | 30 m，空值填补优于 SRTM；**本机没有 tifffile/rasterio**，需要新增依赖或自写 TIFF 解码，暂未接入 | ESA Copernicus（免费注册） |
| ASTER GDEM v3 | `https://lpdaac.usgs.gov/` ⚠️ 需 Earthdata 登录 | 30 m，噪声比 SRTM 大，不推荐用于地平线 | 免费注册 |
| NASADEM | 需 Earthdata 登录 | 30 m，SRTM 改进版（同样要 GeoTIFF 解码） | 免费注册 |
| **Google Earth 地形** | 无公开授权 API/瓦片 | 不提供可编程访问；多数地区本身就是 SRTM/ASTER 派生，并不会比 SRTM 更准 | 不可用（不要抓取） |

实测对比（30 km 半径 → 本表用 15 km，2° 方位步长、45 m 采样）：

| 站点 | skadi ground / max / median | terrarium ground / max / median | 方位向 \|Δhorizon\| 中位/最大 |
|---|---|---|---|
| 北京城区 39.9042N 116.4074E | 53.1 m / 5.49° / 1.04° | 52.7 m / 6.14° / 1.44° | 0.23° / 1.53° |
| 北京西山林区 40.05N 116.10E | 141.0 m / 19.47° / 6.28° | 142.1 m / 20.58° / 6.05° | 0.05° / 2.92° |
| 青藏高原 30.05N 90.10E | 5803.0 m / 39.54° / 12.45° | 5797.4 m / 38.71° / 12.51° | 0.32° / 2.31° |
| 美国大峡谷附近 36.10N 112.10W | 2066.7 m / 0.77° / −1.00° | **1623.4 m / 7.40° / 3.61°** | 4.49° / 7.60° |

结论：

* 全球大部分地区两个源差异在 **0.1–0.3°** 量级（北京城区最大 1.5°），都可以用；
* **美国（3DEP 10 m）差异可达 4–8°**：大峡谷附近 skadi/SRTM 的谷底是空值填补后的
  2066 m（实际谷底约 800 m、谷缘 1600 m），terrarium 明显更接近真实——这种情况下
  应选 `--dem-source terrarium`；
* terrarium 的代价是**瓦片多**：半径 30 km、z13 约 170 块（首次约 10–40 s、2–5 MB），
  之后本地缓存（`data/dem_terrarium/`）秒开；z12 瓦片数减半但像素约 38 m（不如 SRTM）；
* 若追求全球一致的高质量 30 m（山区更好、空值更少），下一步可接 **Copernicus GLO-30**，
  但需要 `tifffile`（纯 Python + numpy，轻量）或 rasterio 做 COG 分块解码。

CLI：`--dem-source {skadi,terrarium} --dem-zoom 11..15 --dem-step-m 45`；
GUI：观测点面板的"地形源"下拉框 + "缩放 z"。

## 6. 现有开源/在线工具对比

| 工具 | 能力 | 与本工具的差异 |
|---|---|---|
| <https://transit-finder.com/>（闭源） | ISS/CSS/HST 对太阳/月球的**单点**过境预报，中心线、带宽、时长 | 无 API、无批量、无带面栅格/GeoJSON；其帮助页称事件前数小时中心线精度约 100 m |
| `b-z/transit-watch`（GPLv3） | 同类：本地计算、中心线 + 带宽、交互地图 | 面向个人观测，两周视界，无不确定度/协方差说明 |
| `beschne/transit-finder`（MIT） | Skyfield + DE421 + CelesTrak 的小脚本 | 单点、无带面、无 CSS |
| `balrog-kun/transit-tracker` | FastAPI 服务 + Telegram 提醒 | 作者自述数学精度有限 |
| **本工具 satocc（MIT）** | **全球带面（GeoJSON 多边形/中心线/逐秒表）+ 多天体 + TLE/OEM 两种星历 + 误差量化 + 完整溯源** | 补上"整条带"与"误差/溯源"这两块 |

## 7. 复现与时间基准

* 本次计算的时间窗口：**2026-11-25（Asia/Shanghai，UTC+8）**
  = 2026-11-24T16:00Z – 2026-11-25T16:00Z。
* TLE：ISS 25544（历元 2026-11-24T21:07:39Z）、CSS 48274（历元 2026-11-24T10:05:14Z），
  均来自 CelesTrak GP（本地缓存，含 URL 与抓取时间）。
* OEM：`CREATION_DATE 2026-11-23T18:47:15`。
* 星历：DE421（`skyfield-data`）；IERS：`astropy-iers-data` 的 finals2000A.all。
* 所有输出的 `*_summary.json` 都记录上述溯源信息。
