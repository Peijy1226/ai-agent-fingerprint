# AI Agent 测试 · 中转站模型真伪指纹鉴定

一个终端工具：把中转站 API 的模型拉出来做多维度「指纹鉴定」，判断它到底是不是标称的那个模型，有没有掺水（换模型 / 降级 / 自建 / 缓存复用 / 截断上下文 / usage 造假）。

顶部有一个动态图标（扫描方块 + 渐变标题 + 扫描条），全程 Live 刷新。

## 快速开始

```bat
cd 纯净版
aitest.cmd -u https://你的中转站/v1 -k sk-xxx -m gpt-4o
```

或者直接用 Python（需要先 `pip install -r requirements.txt`）：

```bat
D:\PyThon\python.exe -m aitest -u https://xxx/v1 -k sk-xxx -m claude-sonnet-4-5
```

没有 key 也能先看效果（内置模拟中转站）：

```bat
aitest.cmd --mock honest        诚实后端，应判可信
aitest.cmd --mock downgrade     同厂降级
aitest.cmd --mock crossvendor   跨厂替换（标 GPT 实际 Claude）
aitest.cmd --mock selfhosted    自建开源后端 + usage 按字符估算
aitest.cmd --mock cached        缓存复用 + 隐藏系统提示
aitest.cmd --mock truncated     上下文截断
```

## 十维指纹

| 维度 | 抓什么 | 权重 |
|---|---|---|
| 参数边界指纹 | 同一批非法/边角参数被谁接受、被谁报错 → 后端签名 | 20 |
| 分词器与 usage 审计 | prompt_tokens 与各分词器期望值比对；usage 是否按字符估算；是否注入隐藏提示 | 18 |
| 能力基线（降智检测） | 36 道自动判分题（含代码执行沙箱），与模型库基线比对 | 18 |
| Agent 能力 | function calling / 并行调用 / 强制调用 / 结果回填 / 结构化输出 | 12 |
| 反伪装专项 | 提示泄露、缓存复用、中途换后端、推理缺失、输出截断、并发限速、错误形状 | 10 |
| 协议与元数据 | 端点、模型列表、响应 id 形态、model 回显、响应头、视觉输入 | 8 |
| 性能指纹 | TTFT / TPS / 流式形态（假流式、事件流格式泄露） | 8 |
| 风格指纹 | 结构化输出特征 + 拒答话术，与各家族基线比对 | 6 |
| 上下文窗口 | 针尖检索实测（deep 模式或 `--context`） | 5 |
| 自报身份 | 模型自报型号 / 厂商 / 知识截止（可被提示词伪造，权重最低） | 4 |

最终：**信任度 = 加权维度分 − 红旗扣分**，0-100%，并给出评级（可信 / 基本可信 / 可疑 / 高危）、判定置信度、掺水类型和「实际模型推断」证据链。

## 输出

- 终端：全量表格（每个探针的明细表 + 指标表 + 关键发现 + 信任度仪表）
- `reports/<模型>-<时间>.json`：全量原始证据（每个请求的原始响应、全部指标）
- `reports/<模型>-<时间>.md`：可读报告

## 测试库热更新

测试库（模型库 / 参数矩阵 / 分词器探针 / 题库 / 风格基线 / 伪装手法库）都是 `data/*.json`，可热更新：

```bat
aitest.cmd --update-check          只检查
aitest.cmd --update                立即更新（差异下载 + sha256 校验 + 自动备份）
aitest.cmd --import 某个目录        从本地导入
aitest.cmd --rollback              回滚到上次更新前
aitest.cmd --list-spoof            查看已知伪装手法与覆盖情况
aitest.cmd --manifest              查看当前测试库清单
```

更新源可用 `--update-url` 或环境变量 `AITEST_UPDATE_URL` 覆盖。启动时会自动检查一次（`--no-update-check` 关闭）。

## 官方基线校准（最强手段）

用自己的官方 key 跑一遍，存为该模型的基线；之后测任何中转站都会与官方基线直接对比：

```bat
aitest.cmd -u https://api.openai.com/v1 -k sk-官方key -m gpt-4o --calibrate
```

## 常用参数

| 参数 | 说明 |
|---|---|
| `--mode quick/full/deep` | quick≈40 次调用，full≈110 次，deep 额外测长上下文 |
| `--only params,tokenizer` | 只跑指定探针 |
| `--skip style,perf` | 跳过指定探针 |
| `--watch 30 --watch-rounds 6` | 每 30 分钟复测一次，抓「检测期白名单路由」 |
| `--fail-under 70` | 信任度低于 70 时退出码为 1（可接 CI） |
| `--no-verify` | 关闭 TLS 校验 |
| `--header "K: V"` | 附加请求头 |
| `--context --max-context-tokens 64000` | 强制做上下文实测并限制长度 |
| `--no-metrics` | 不打印指标明细表 |

环境变量：`AITEST_BASE_URL` / `AITEST_API_KEY` / `AITEST_MODEL` / `AITEST_UPDATE_URL` / `AITEST_DATA_DIR` / `AITEST_HOME`。

## 覆盖的模型

内置 90+ 模型（GPT / Claude / Gemini / MiniMax / DeepSeek / Qwen / GLM / Kimi / Doubao / Grok / Llama / Mistral / Command / 文心 / 混元 / 星火 / Yi / Step / 百川 等），含各家的 Agent 向模型。模型库没有的模型会按家族关键词推断，并把该维度置信度调低。

## 已知边界（诚实说明）

- 结论是概率性的。中转站可以伪造 usage 数字、可以注入系统提示模仿风格、可以只在检测时切回真模型。
- 同厂同代的量化 / 蒸馏版最难测，需要官方基线（`--calibrate`）才稳。
- 非 OpenAI 家族没有可离线精确计算的分词器，只做 ±25% 的粗判。
- 参数边界签名可能因中转站自己做参数校验而失真（工具会识别为「宽松网关」并下调置信度）。
- 工具只判模型真伪，不算钱、不检测隐私侧信道。

## 目录

```
纯净版/
  aitest/            源码（client / probes / scoring / report / updater / ui / cli / mockrelay）
  data/              测试库（可热更新）
  aitest.cmd         启动器
  reports/           报告输出
  .aitest/           本地状态（校准基线、更新备份、日志）
```
