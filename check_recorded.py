"""Run from the repository root. Does not bind a port or read photographs."""
import asyncio
import os
import sys

async def check():
    if os.getenv("RETINQ_UPLOADS","0") != "0":
        raise RuntimeError("Run this check with RETINQ_UPLOADS=0")
    from retinq_web.app import app, health, sample
    async with app.router.lifespan_context(app):
        if await health() != {"status":"ok","mode":"recorded","model_loaded":False}:
            raise RuntimeError("Unexpected health response")
        for label in ["View recorded example","Uploads off","/example.pdf"]:
            if label not in app.state.page:
                raise RuntimeError(f"Missing page element: {label}")
        if not (await sample()).body.startswith(b"%PDF-"):
            raise RuntimeError("Invalid example report")
        if {"torch","torchvision","cv2"} & set(sys.modules):
            raise RuntimeError("Unexpected inference import")
    print("PASS | recorded demo | model unloaded | uploads off | example PDF")

if __name__=="__main__":
    asyncio.run(check())
