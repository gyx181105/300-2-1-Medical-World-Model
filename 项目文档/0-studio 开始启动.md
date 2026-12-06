# 启动前端


npm run dev -- --port 3021   

# 启动后端
PYTHONPATH=. uvicorn apps.back.studio:app \
    --host 127.0.0.1 --port 8001 --reload



