"""The agent's tools.

Four basic tools, each with a typed argument model so every call can be
validated (and scored) before it runs:

    search_papers(query, top_k)   find chunks relevant to a query
    get_chunk(chunk_id)           fetch one chunk by id, e.g. "P02:c03"
    list_papers()                 the library catalogue (ids and titles)
    calculator(expression)        safe arithmetic, e.g. "0.88 - 0.71"

The same registry feeds three places: the demo planner (rule based), the
live planner (OpenAI function calling, schemas generated from the models
below) and the tool evals (evals/tool_checks.py).
"""

from __future__ import annotations

import ast
import operator
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable

from pydantic import BaseModel, Field, ValidationError

from app.retriever import chunk_by_id, corpus, retrieve
from app.schema import ToolCall


class SearchPapersArgs(BaseModel):
    query: str = Field(min_length=3, description="What to look for, in plain words")
    top_k: int = Field(default=6, ge=1, le=20, description="How many chunks to return")


class GetChunkArgs(BaseModel):
    chunk_id: str = Field(pattern=r"^P\d{2}:c\d{2,3}$", description='Chunk id like "P02:c03"')


class ListPapersArgs(BaseModel):
    pass


class CalculatorArgs(BaseModel):
    expression: str = Field(min_length=1, max_length=120, description='Arithmetic only, e.g. "0.88 - 0.71"')


# --- implementations ---------------------------------------------------------

def _search_papers(args: SearchPapersArgs) -> dict:
    chunks, backend = retrieve(args.query, args.top_k)
    return {"backend": backend, "chunks": [c.model_dump() for c in chunks]}


def _get_chunk(args: GetChunkArgs) -> dict:
    c = chunk_by_id(args.chunk_id)
    if c is None:
        raise LookupError(f"no chunk {args.chunk_id} in the library")
    return {"chunk": c.model_dump()}


def _list_papers(args: ListPapersArgs) -> dict:
    seen: dict[str, dict] = {}
    for c in corpus():
        seen.setdefault(c.paper_id, {"paper_id": c.paper_id, "title": c.paper_title, "abstract_chunk_id": c.chunk_id})
    return {"papers": list(seen.values())}


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("only numbers and + - * / ( ) are allowed")


def _calculator(args: CalculatorArgs) -> dict:
    value = _safe_eval(ast.parse(args.expression.replace(",", ""), mode="eval"))
    return {"expression": args.expression, "result": round(value, 4)}


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    fn: Callable[[Any], dict]

    def openai_schema(self) -> dict:
        schema = self.args_model.model_json_schema()
        schema.pop("title", None)
        return {"type": "function", "function": {"name": self.name, "description": self.description, "parameters": schema}}


TOOLS: dict[str, Tool] = {
    t.name: t
    for t in [
        Tool("search_papers", "Search the paper library for chunks relevant to a query.", SearchPapersArgs, _search_papers),
        Tool("get_chunk", "Fetch the full text of one chunk by its id, e.g. P02:c03.", GetChunkArgs, _get_chunk),
        Tool("list_papers", "List every paper in the library with its id and title.", ListPapersArgs, _list_papers),
        Tool("calculator", "Do arithmetic on numbers found in the papers, e.g. a difference between two results.",
             CalculatorArgs, _calculator),
    ]
}


def summarise(name: str, result: dict) -> str:
    if name == "search_papers":
        return f"{len(result['chunks'])} chunks: " + ", ".join(c["chunk_id"] for c in result["chunks"])
    if name == "get_chunk":
        return f"{result['chunk']['chunk_id']} ({result['chunk']['section']})"
    if name == "list_papers":
        return f"{len(result['papers'])} papers"
    if name == "calculator":
        return f"{result['expression']} = {result['result']}"
    return ""


def call_tool(name: str, args: dict) -> ToolCall:
    """Validate the arguments, run the tool, and record everything."""
    t0 = time.perf_counter()
    call = ToolCall(call_id=f"call_{uuid.uuid4().hex[:8]}", name=name, args=args)
    tool = TOOLS.get(name)
    if tool is None:
        call.ok, call.args_valid, call.error = False, False, f"unknown tool {name!r}"
    else:
        try:
            parsed = tool.args_model(**(args or {}))
        except ValidationError as exc:
            call.ok, call.args_valid, call.error = False, False, f"bad arguments: {exc.errors()[0]['msg']}"
        else:
            try:
                call.result = tool.fn(parsed)
                call.result_summary = summarise(name, call.result)
            except Exception as exc:
                call.ok, call.error = False, f"{type(exc).__name__}: {exc}"
    call.duration_ms = round((time.perf_counter() - t0) * 1000, 2)
    return call
