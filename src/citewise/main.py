from contextlib import asynccontextmanager
from typing import Annotated

import gradio as gr
from fastapi import Depends, FastAPI, HTTPException
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from citewise.api.ask import router as ask_router
from citewise.api.laws import router as laws_router
from citewise.db import engine, get_session
from citewise.ui import CSS, ON_LOAD, page


@asynccontextmanager
async def lifespan(app: FastAPI):
     # Code before yield = startup (like onModuleInit)
    yield
    # Code after yield = shutdown (like onApplicationShutdown)
    await engine.dispose()

app = FastAPI(title="CiteWise API", lifespan=lifespan)
app.include_router(ask_router)  # adds POST /ask
app.include_router(laws_router)  # adds GET /laws/{celex}.pdf

SessionDep = Annotated[AsyncSession, Depends(get_session)]



@app.get("/health")
async def health_check(session: SessionDep):
    try:
        result = await session.execute(
            text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
        )
    except (SQLAlchemyError, OSError) as exc:
        print(f"Database connection error: {exc}")
        raise HTTPException(status_code=503, detail="Database connection error") from exc

    return {"status": "healthy", "vector_extension_version": result.scalar()}


# The web page, in the same app: http://localhost:8000/ui
app = gr.mount_gradio_app(
    app, page, path="/ui", css=CSS, js=ON_LOAD, footer_links=[], run_history=False
)
