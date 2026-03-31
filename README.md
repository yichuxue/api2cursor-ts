# API 2 Cursor (TypeScript)

让 Cursor 通过第三方中转站使用任意 LLM 模型的 API 代理服务。

Python 版本: [api2cursor](https://github.com/yichuxue/api2cursor)

## 快速开始

```bash
bun install
cp .env.example .env
# 编辑 .env 填入中转站地址和密钥
bun run src/index.ts
```

### Docker 部署

```bash
cp .env.example .env
# 编辑 .env
docker compose up -d
```

服务启动后访问 `http://localhost:3029/admin` 进入管理面板。

## 配置

### 环境变量

| 变量 | 说明 | 默认值 |
|---|---|---|
| `PROXY_TARGET_URL` | 上游中转站地址 | `https://api.anthropic.com` |
| `PROXY_API_KEY` | 上游 API 密钥 | |
| `PROXY_PORT` | 服务监听端口 | `3029` |
| `API_TIMEOUT` | 请求超时（秒） | `300` |
| `ACCESS_API_KEY` | 访问鉴权密钥，留空不启用 | |
| `DEBUG` | 兼容旧版调试开关 | `false` |
| `DEBUG_MODE` | 调试模式：`off` / `simple` / `verbose` | `off` |

### 模型映射

在管理面板 (`/admin`) 中配置模型映射，支持按模型分流到不同中转站和协议格式。

### 在 Cursor 中配置

1. 打开 Cursor 设置 → Models
2. 添加自定义模型，名称填映射中配置的 Cursor 模型名
3. Override OpenAI Base URL 填 `http://localhost:3029`
4. API Key 填 `ACCESS_API_KEY` 的值（未配置则随意填）

## 项目结构

```text
api2cursor-ts/
├── src/
│   ├── index.ts                 # 启动入口 (Bun.serve)
│   ├── config.ts                # 环境变量配置
│   ├── settings.ts              # 持久化配置管理
│   ├── types.ts                 # TypeScript 类型定义
│   ├── routes/
│   │   ├── chat.ts              #   /v1/chat/completions
│   │   ├── responses.ts         #   /v1/responses
│   │   ├── messages.ts          #   /v1/messages
│   │   ├── admin.ts             #   管理面板 + API
│   │   └── common.ts            #   路由公共工具
│   ├── adapters/
│   │   ├── cc-anthropic-adapter.ts
│   │   ├── cc-gemini-adapter.ts
│   │   ├── openai-compat-fixer.ts
│   │   └── responses-cc-adapter.ts
│   └── utils/
│       ├── http.ts
│       ├── tool-fixer.ts
│       ├── think-tag.ts
│       ├── thinking-cache.ts
│       ├── request-logger.ts
│       └── usage-tracker.ts
└── static/                      # 管理面板前端
```

## 许可证

[MIT](LICENSE)
