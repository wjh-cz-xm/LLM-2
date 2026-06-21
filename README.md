# LLM-2 — 多模型聚合 Dashboard

将 DeepSeek、SiliconFlow、OpenRouter、小米 MiMo、百度 AI Studio、智谱 AI，以及厦门大学校内平台（晓懂、Box AI）统一聚合到一个 LiteLLM 代理 + Web 管理面板。

## 架构

```
浏览器/外部 Agent
      |
      v
 Dashboard (:5000)  ── FastAPI，托管下面 3 个子进程
      |
      +──> LiteLLM (:4000)   ── 中枢代理，路由到各云端模型
      +──> XiaoDong (:8800)  ── 晓懂 OpenAI 兼容代理
      +──> XMU Box (:8801)   ── Box AI OpenAI 兼容代理
```

Dashboard 同时对外暴露 OpenAI 兼容端点（`/v1/chat/completions`、`/v1/models`），外部 Agent 可直接连 `http://localhost:5000/v1`。

## 核心设计

**单一数据源**：所有模型只在 models.yaml 定义一处，包含 LiteLLM 路由参数与能力标签。build_config.py 据此生成 LiteLLM 的 config.yaml，Dashboard 据此读取能力标签。加/改/删模型只动这一个文件，重启即生效。

**凭证零硬编码**：API key 与学号密码全部在 .env（不入 git），源码不含任何密钥。

## 快速开始

1. 安装依赖：`pip install -r requirements.txt`
2. 配置环境变量：`Copy-Item .env.example .env`，编辑 .env 填入真实 key 与学号密码
3. 启动：`.\start.ps1`，浏览器打开 http://localhost:5000
4. 停止：`.\stop.ps1`

## 目录结构

```
LLM-2/
├── models.yaml          # 模型单一数据源（人编辑的唯一文件）
├── build_config.py      # models.yaml -> config.yaml 构建器
├── config.yaml          # 生成产物（gitignore）
├── .env                 # 密钥（gitignore，从 .env.example 复制）
├── start.ps1            # 唯一启动入口
├── stop.ps1
├── dashboard/
│   ├── server.py        # FastAPI 管理面板
│   ├── index.html       # 前端 UI
│   └── file_reader.py   # 文件解析（OCR 走 GLM-4.6V-Flash）
└── services/
    ├── xiaodong/        # 晓懂代理（FastAPI）
    │   ├── server.py
    │   ├── xiaodong_api.py
    │   └── tronclass_api.py
    └── xmu_box/         # XMU Box 代理（FastAPI）
        ├── server.py
        └── xmu_box_api.py
```

## 添加模型

编辑 models.yaml，加一条：

```yaml
  - name: my-model
    litellm:
      model: openai/my-model
      api_base: https://api.example.com/v1
      api_key: os.environ/MY_API_KEY
    capabilities:
      provider: MyProvider
      tools: true
      vision: false
      thinking: false
      search: false
```

若用了新 key，在 .env 和 .env.example 各加一行。重启即可。

## 动态别名

在 Dashboard 网页里可创建别名（如 fast -> deepseek-v4-flash），存于 dashboard/aliases.json。别名经 Dashboard 的 /v1 端点自动解析。

## 备注

- TronClass / Box AI 的 Cookie 缓存在 ~/.llm2/，过期会自动用账号密码重新登录。
- 晓懂需先有有效的 Cookie（来自 xmu_rollcall）或正确的学号密码；IDS 启用验证码时直接登录可能失败，此时依赖 Cookie 缓存。
