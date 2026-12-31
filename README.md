# School Promo Video Skill

可复用的本地高校/学院专业宣传片自动生产 Antigravity Skill：从学校官网抓取核心指标与获奖成绩、渲染 1080p/30fps 宣传片、执行 FFmpeg 调色与 `-14 LUFS` 响度对齐，并通过 1fps 抽帧 QA 门禁（亮度均值、黑边、四角小字、重复帧率）完成质量验收。

## 目录结构

```text
school-promo-video-skill/
├── SKILL.md                  # Skill 定义（触发条件、参数、命令、QA 阈值）
├── config/
│   └── sample_job.json       # 示例任务配置
├── presets/
│   ├── tech-blue.json        # 科技蓝
│   ├── warm-humanities.json  # 人文暖
│   └── academic-classic.json # 学术沉稳
├── schemas/
│   └── data.schema.json      # data.json 校验规范
└── scripts/
    ├── scrape_school.py      # 01 数据采集（含 anti-bot 降级模板）
    ├── render_and_grade.py   # 02/03 1080p30 渲染与 FFmpeg 调色
    ├── qa_video.py           # 04 1fps 抽帧 QA 与接触表
    └── run_pipeline.py       # 端到端编排（含亮度失败 1 次自动重试）
```

## 快速开始

```powershell
python scripts/run_pipeline.py --config config/sample_job.json --run-id v1_trial
```

完整触发条件、必填参数、单步命令与 QA 验收阈值请查看 [SKILL.md](./SKILL.md)。
