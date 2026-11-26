"""FastAPI 앱. 실행: uv run uvicorn devdocs_agent.api.main:app --port 8000"""

import os
from contextlib import asynccontextmanager

import psycopg
from dotenv import load_dotenv
from fastapi import FastAPI
from mcp import Client

from devdocs_agent.api import approvals, chat
from devdocs_agent.db.repo import Store
from devdocs_agent.llm.profiles import ROOT, load, resolve_embed
from devdocs_agent.mcp_client.client import ToolBox, server_params
from devdocs_agent.rag.search import Searcher

load_dotenv(ROOT / ".env")  # 설정값은 요청 때 os.getenv 로 읽으므로 import 뒤에 불러도 된다
load()  # 프로필 검사(allow_egress)를 시작할 때 한 번 돌려, 잘못된 설정이면 서버가 뜨지 않게 한다


@asynccontextmanager
async def lifespan(app: FastAPI):
    """검색기와 MCP 서버 연결은 서버를 띄울 때 한 번 만든다. 요청마다 만들면 그만큼 답이 늦어진다.
    MCP 서버(devdocs-tools)는 하위 프로세스로 띄우고 stdio 로 붙는다. 앱이 내려가면 연결을 닫고 프로세스도 끝난다."""
    conn = psycopg.connect(os.environ["DATABASE_URL"], autocommit=True)  # 읽기만 하므로 트랜잭션을 열어 두지 않는다
    app.state.searcher = Searcher(conn, resolve_embed())
    app.state.store = Store()
    async with Client(server_params()) as mcp:
        app.state.toolbox = ToolBox(mcp)
        await app.state.toolbox.load()
        yield
    conn.close()


app = FastAPI(title="devdocs-agent", lifespan=lifespan)
app.include_router(chat.router)
app.include_router(approvals.router)