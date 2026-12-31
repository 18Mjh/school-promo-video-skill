---
name: school-promo-video
description: >-
  可复用的本地学校/专业宣传片自动生产 Skill：输入学校官网 URL、专业名称与风格参数，
  自动抓取核心指标与获奖成绩输出标准 data.json，渲染 1080p/30fps 无四角小字视频，
  经 FFmpeg 预设调色与 -14 LUFS 响度统一后执行 1fps 抽帧 QA（亮度均值、黑边、
  四角小字、窗口 SSIM 重复帧率）与亮度失败自动重试修复。
---

# 学校宣传片自动生产 Skill（`school-promo-video`）

4 阶段解耦本地流水线：

```text
01_scrape (scrape_school.py)
  → 02_render + 03_grade (render_and_grade.py)
  → 04_qa (qa_video.py)
```

---

## 1. 触发条件

当用户提出以下任一需求时激活本 Skill：

- 给定学校/学院官网 URL 与专业名称，自动生成或重新渲染 1080p/30fps 宣传片；
- 切换宣传片风格预设（`tech-blue`、`warm-humanities`、`academic-classic`）或微调曝光/对比度/饱和度/曲线/时长等参数；
- 仅对已有 `data.json` 或成片重跑 FFmpeg 调色与 `-14 LUFS` 音频响度对齐；
- 对宣传片成片执行 1fps 抽帧 QA（检查平均亮度、黑边、四角小字、重复帧率）并导出接触表与验收报告。

---

## 2. 必填参数与风格配置

任务通过 JSON 配置文件（参考 `config/sample_job.json`）传入：

| 字段 | 必填 | 类型 | 说明 |
| :--- | :---: | :--- | :--- |
| `school_url` | **是** | `string` | 学校或学院官网入口 URL |
| `major_name` | **是** | `string` | 目标专业/学院名称（用于检索与画面标题） |
| `style.preset` | **是** | `string` | `tech-blue`（科技蓝）\| `warm-humanities`（人文暖）\| `academic-classic`（学术沉稳） |
| `duration_sec` | **是** | `number` | 目标成片时长（秒），按比例切分 `intro` / `body` / `outro` |
| `style.overrides` | 否 | `object` | 覆盖预设中的单项 `eq`、`colorbalance`、`curves`、`palette` 参数 |
| `intro_outro.intro_ratio` | 否 | `number` | 片头占比，默认 `0.15` |
| `intro_outro.outro_ratio` | 否 | `number` | 片尾占比，默认 `0.15` |
| `fallback_awards_json` | 否 | `string\|null` | 官网反爬/空结果时的手工核实数据补录文件路径 |

> **采集降级规则**：若目标官网触发反爬（如 HTTP 403/429）、网络异常或未解析出有效获奖/指标，`scrape_school.py` 会导出 `01_scraped/awards.template.json` 供手工补录，并优先载入 `--fallback` 文件（否则写入 `mode: "fallback"` 演示数据确保流程可运行，且在 `note` 中明确标记）。

---

## 3. 执行命令与运行环境

### 依赖环境

- Python 3.10+（依赖 `Pillow`、`numpy`、`requests`）
- `ffmpeg` 与 `ffprobe` 已加入系统 `PATH`
- 无外部 OCR / `cv2` / `bs4` 强依赖；Windows 优先使用 `msyhbd.ttc` / `msyh.ttc` / `simhei.ttf` 中文字体

### 一键全流程执行

```powershell
python scripts/run_pipeline.py --config config/sample_job.json --run-id v1_trial
```

### 分阶段单步命令

```powershell
# 1. 抓取数据（输出 data.json，失败时输出 awards.template.json）
python scripts/scrape_school.py --url <URL> --major "<MAJOR>" --out runs/<id>/01_scraped [--fallback <json>]

# 2. 渲染 1080p/30fps + FFmpeg 调色与响度对齐
python scripts/render_and_grade.py --data runs/<id>/01_scraped/data.json --preset tech-blue --presets-dir presets --duration 15 --out runs/<id> [--overrides <json_str>] [--brightness-delta <float>] [--intro-ratio 0.15] [--outro-ratio 0.15]

# 3. 1fps 抽帧 QA 与接触表
python scripts/qa_video.py --video runs/<id>/03_graded/final_1080p30.mp4 --out runs/<id>/04_qa --render-meta runs/<id>/02_render/render_meta.json
```

### 运行产物结构（`runs/<run_id>/`）

- `01_scraped/data.json`（及降级时的 `awards.template.json`）
- `02_render/raw_1080p30.mp4`、`ambient.wav`、`render_meta.json`
- `03_graded/final_1080p30.mp4`、`before_after_split.png`
- `04_qa/contact_sheet.png`、`qa_report.json`、`qa_report.md`、`frames/`、`anomalies/`
- `run_manifest.json`

---

## 4. QA 验收阈值与失败处理

### 4.1 流规格（`ffprobe`）

| 参数 | 硬性要求 |
| :--- | :--- |
| 视频编码 | `h264` |
| 分辨率 | `1920x1080` |
| 帧率 | `30fps`（允许 `29.97..30.03`） |
| 像素格式 | `yuv420p` |
| 音频编码与响度 | `aac` 双声道，经 `loudnorm=I=-14:TP=-1.5:LRA=11` 对齐至 `-14 LUFS` |

### 4.2 1fps 抽帧硬指标门禁

抽帧命令：`ffmpeg -y -v error -i <video> -vf fps=1 <qa_dir>/frames/frame_%03d.png`

| 检查项 | 判定规则与验收阈值 | 豁免区间 | 失败处理 |
| :--- | :--- | :--- | :--- |
| **平均亮度 Y** | 按 ITU-R BT.709（`0.2126R + 0.7152G + 0.0722B`）计算，**每帧** `mean_Y ∈ [55.0, 210.0]` | 无豁免 | 按 `recommended_brightness_delta` 自动重试渲染调色 **1 次**；复检仍失败则阻断 |
| **黑边 / Letterbox** | 检查上下左右外围 **4%** 条带，不得出现 `mean_Y < 12.0` 且 `std_Y < 6.0` | 无豁免 | 直接判 fail，导出异常帧与报告 |
| **四角小字 / 水印** | 四角各裁切 **15% × 15%** ROI，检测 L1 梯度 `> 45` 且 `11×11` 局部中值残差 `> 28` 的高对比细笔画密度；渲染侧所有文本严格限制在安全区 `[310..1610, 180..900]` 内 | 豁免 `outro` | 直接判 fail，导出异常帧与报告 |
| **重复帧率与连续重复** | 480×270 灰度图 `11×11` 窗口 SSIM，`SSIM > 0.995` 判为重复帧对；报告总 `duplicate_frame_rate`，且 **`body` 内连续重复帧数 `< 3`**（即不得出现 ≥ 2 个连续帧对 `SSIM > 0.995`） | 豁免 `intro`、`outro` | 直接判 fail，导出异常帧与报告 |

### 4.3 阻断机制

- 任一门禁不通过时，`qa_video.py` 返回退出码 **`1`**，并在 `04_qa/anomalies/` 保存带红框标注的异常帧；
- `run_pipeline.py` 仅在亮度门禁失败时自动归档初次报告至 `04_qa_attempt1/` 并携带 `recommended_brightness_delta` 重试 **1 次**；二次仍不通过则返回非零退出码，禁止将成片标记为可交付。
