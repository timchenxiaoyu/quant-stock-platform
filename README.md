# A 股量化选股平台

基于 Qlib + Tushare Pro 的个人全流程 A 股量化选股平台。

## 界面预览

![模型训练](docs/screenshots/model-training.png)

## 功能模块

- **数据管道** — Tushare Pro 数据采集，自动转换 Qlib 格式，每日增量更新
- **因子分析** — Alpha158/Alpha360 因子计算，IC/ICIR 分析，自定义因子
- **模型训练** — LightGBM/XGBoost/CatBoost/MLP/LSTM/GRU 等模型训练与评估
- **策略回测** — TopK 策略回测，绩效分析，净值曲线，月度热力图
- **模拟交易** — 虚拟账户，自动调仓，持仓监控，每日净值跟踪
- **信号推送** — 企业微信/邮件/Server酱 推送选股结果和调仓信号

## 技术栈

- **后端**: FastAPI + Celery + PostgreSQL + Redis
- **前端**: Next.js + Ant Design 5 + ECharts
- **核心引擎**: Qlib + Tushare Pro
- **部署**: Docker Compose

## 快速开始

### 1. 环境准备

```bash
# 克隆项目
git clone <repo-url> && cd quant-stock-platform

# 复制环境变量配置
cp backend/.env.example backend/.env
# 编辑 .env 填写 TUSHARE_TOKEN 等配置
```

### 2. Docker Compose 启动

```bash
docker-compose up -d
```

服务启动后：
- 前端: http://localhost:3000
- 后端 API: http://localhost:8000
- API 文档: http://localhost:8000/docs

### 3. 初始化数据

```bash
# 全量拉取历史数据（首次运行）
python scripts/init_data.py --token YOUR_TOKEN --start 20150101
```

### 4. 本地启动（不使用 Docker）

前提：本地已安装 PostgreSQL 和 Redis 并正常运行。

#### 4.1 创建 conda 环境并安装依赖

```bash
# 创建 Python 3.11 环境（Qlib 要求 3.8~3.12）
conda create -n quant python=3.11 -y
conda activate quant

# 安装后端依赖
cd backend
pip install -r requirements.txt
```

#### 4.2 创建数据库并配置环境变量

```bash
# 创建 PostgreSQL 数据库
PGPASSWORD=postgres psql -h localhost -U postgres -c "CREATE DATABASE quant_platform;"

# 复制并编辑环境变量（填入你的 Tushare Token）
cp .env.example .env
```

#### 4.3 启动服务（开 3 个终端）

**终端 1 — FastAPI 后端：**

```bash
source ~/miniconda3/bin/activate quant
cd ~/Projects/quant-stock-platform/backend
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

**终端 2 — Celery Worker：**

```bash
cd ~/Projects/quant-stock-platform
bash scripts/start_worker.sh
```

**终端 3 — Next.js 前端：**

```bash
cd ~/Projects/quant-stock-platform/frontend
npm install
npm run dev
```

启动后访问：
- 前端页面: http://localhost:3000
- 后端 API: http://localhost:8000
- Swagger 文档: http://localhost:8000/docs

#### 4.4 初始化数据

```bash
source ~/miniconda3/bin/activate quant
cd ~/Projects/quant-stock-platform/backend
python ../scripts/init_data.py --token YOUR_TOKEN --start 20150101
```

## 项目结构

```
quant-stock-platform/
├── backend/                # FastAPI 后端
│   ├── app/
│   │   ├── api/            # API 路由
│   │   ├── core/           # 核心引擎（数据同步/因子/模型/回测/交易/推送）
│   │   ├── models/         # SQLAlchemy ORM 模型
│   │   ├── schemas/        # Pydantic 数据模型
│   │   ├── tasks/          # Celery 异步任务
│   │   ├── config.py       # 配置
│   │   ├── database.py     # 数据库连接
│   │   ├── celery_app.py   # Celery 配置
│   │   ├── scheduler.py    # 定时任务
│   │   └── main.py         # FastAPI 入口
│   └── requirements.txt
├── frontend/               # Next.js 前端
│   └── src/
│       ├── app/            # 页面（App Router）
│       ├── components/     # 通用组件
│       ├── services/       # API 调用
│       └── hooks/          # 自定义 Hooks
├── scripts/                # 运维脚本
├── docker-compose.yml
└── README.md
```
