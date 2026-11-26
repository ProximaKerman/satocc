# Contributing to satocc

感谢你愿意改进 satocc！这是一个研究/观测辅助工具，优先保证**几何正确性**和
**可复算性**，其次才是界面。

## 环境

```bash
python -m venv .venv
. .venv/Scripts/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest tests -q
python scripts/gui_smoke.py       # 可选：真实 Tkinter 冒烟测试
```

要求 Python ≥ 3.10；Windows 10/11 x64 为主要验证平台。

## 提交改动

1. 先开 issue 描述问题/需求，避免大改动方向不一致；
2. 从 `main` 建分支，提交信息用英文或中文皆可，写清“改了什么、为什么”；
3. 涉及几何/历表/坐标的改动，必须给出可复算的验证（脚本、数值对比或测试）；
4. 提交前至少跑通 `pytest tests -q`；界面改动请附截图；
5. PR 里说明测试环境（Python/OS）和已知限制。

## 不要提交

- `data/`、`dem/`、`out/`、`dist/`、`build/` 等运行时/构建产物；
- 地图瓦片缓存（尤其 Esri 卫星影像）和第三方限制分发的数据；
- 任何 API key、cookie、个人路径或本机绝对路径；
- 大文件请通过 Releases/外部数据源提供，不要直接进 git 历史。

## 代码风格

- 保持纯 Python + numpy 可复算；不要为了界面方便在几何层引入隐藏状态；
- 新增数据源请写进 `README.md` 的“数据来源”和 `docs/data_sources.md`，注明许可；
- 新增/修改 CLI 参数时同步更新 README 和测试；
- 时间一律用 JD（TT/UTC 明确标注）或带时区的 datetime，禁止裸时间。

## 报告问题

请附：`satocc doctor` 输出、复现命令/截图、日期/站点/NORAD、以及是否使用官方 OEM。
独立几何预报的误差主要来自 TLE 龄期；报告偏差时请同时给 TLE 历元。
