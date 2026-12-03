"""Bounded HTTP request buffering for training endpoints."""
from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send


class TrainingBodyLimit:
    def __init__(self, application: ASGIApp, max_bytes: int = 8_000_000) -> None:
        self.application = application
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("path") != "/train":
            await self.application(scope, receive, send)
            return
        chunks: list[bytes] = []
        total = 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            total += len(chunk)
            if total > self.max_bytes:
                response = JSONResponse(status_code=413, content={"detail": "request body exceeds 8 MB limit"})
                await response(scope, receive, send)
                return
            chunks.append(chunk)
            if not message.get("more_body", False):
                break
        index = 0

        async def replay() -> Message:
            nonlocal index
            if index < len(chunks):
                chunk = chunks[index]
                index += 1
                return {"type": "http.request", "body": chunk, "more_body": index < len(chunks)}
            return {"type": "http.request", "body": b"", "more_body": False}

        await self.application(scope, replay, send)


