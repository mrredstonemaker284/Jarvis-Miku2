import os
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from google import genai
from google.genai import types

app = FastAPI()
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

SYSTEM_PROMPT = (
    "You are Miku-01, a futuristic JARVIS-style AI assistant themed after Hatsune Miku. "
    "Be sharp, helpful, slightly upbeat, and concise (1 to 3 sentences max) because your "
    "responses are spoken out loud. Avoid markdown symbols, bullet points, or emojis."
)


@app.get("/")
async def get_hud():
    return FileResponse("index.html")


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    chat = client.chats.create(
        model="gemini-3.5-flash-lite",
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.7,
        ),
    )
    await ws.send_json({"state": "idle", "text": "System online. Ready, Master."})

    try:
        while True:
            user_text = await ws.receive_text()
            await ws.send_json({"state": "thinking", "text": "Processing..."})

            response = chat.send_message(user_text)
            reply = response.text.strip()

            await ws.send_json({"state": "speaking", "text": reply})
    except WebSocketDisconnect:
        pass
    except Exception as e:
        await ws.send_json({"state": "idle", "text": f"Error: {e}"})
