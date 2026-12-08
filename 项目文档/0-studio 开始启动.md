# Studio 启动

## 启动 studio 后端

```bash
cd /path/to/300-2-1-Medical-World-Model
PYTHONPATH=. uvicorn apps.back.studio:app \
    --host 127.0.0.1 --port 8001 --reload
```

健康检查：http://127.0.0.1:8001/health

## 启动 studio 前端

另开终端：

```bash
cd /path/to/300-2-1-Medical-World-Model/apps/studio
npm run dev
```

打开 http://localhost:5173（Vite 默认；后端由 `vite.config.ts` 代理到 `127.0.0.1:8001`）。
