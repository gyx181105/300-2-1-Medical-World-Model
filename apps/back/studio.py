
"""
MWM Studio 轻量训练管理服务。

不依赖旧版推理模型。

启动：
PYTHONPATH=. uvicorn apps.back.studio:app \
    --host 127.0.0.1 --port 8001 --reload
"""

from fastapi import FastAPI

from apps.back.routes import training_runs, simulation_lab, algorithm_jobs, state_evolution


app = FastAPI(
    title="DR.SEEK Medical World Model Studio",
    version="0.1.0",
    description="医疗世界模型科研训练管理平台",
)

app.include_router(training_runs.router)
app.include_router(simulation_lab.router)
app.include_router(algorithm_jobs.router)
app.include_router(state_evolution.router)
from apps.back.routes import feature_engineering, hospital_data
app.include_router(feature_engineering.router)
app.include_router(hospital_data.router)


@app.get("/health")
def health():

    return {
        "status": "ok",
        "service": "MWM Studio",
        "version": "0.1.0",
        "research_only": True,
    }
