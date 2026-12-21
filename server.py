import os
import json
import httpx
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from google import genai
from google.genai import types

app = FastAPI()
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

# Stores latest GPS coordinates per active connection
current_coords = {"lat": None, "lon": None}

WMO_CODES = {
    0: "clear skies",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "foggy",
    51: "light drizzle",
    61: "light rain",
    63: "rain",
    65: "heavy rain",
    71: "light snow",
    73: "snow",
    80: "rain showers",
    95: "thunderstorms",
}


def get_current_weather() -> str:
    """Fetches the current live weather for the user's shared browser location."""
    lat, lon = current_coords["lat"], current_coords["lon"]
    if lat is None or lon is None:
        return "Location permission has not been granted yet. Ask the user to click Enable Location in the HUD."
    try:
        url = (
            f"https://api.open-meteo.com/v1/forecast"
            f"?latitude={lat}&longitude={lon}"
            f"&current=temperature_2m,relative_humidity_2m,weather_code,wind_speed_10m"
            f"&temperature_unit=fahrenheit&wind_speed_unit=mph"
        )
        r = httpx.get(url, timeout=8.0)
        data = r.json()["current"]
        cond = WMO_CODES.get(data["weather_code"], "mixed conditions")
        return (
            f"Current weather: {data['temperature_2m']}°F, {cond}, "
            f"humidity {data['relative_humidity_2m']}%, wind {data['wind_speed_10m']} mph."
        )
    except Exception as e:
        return f"Could not fetch weather right now: {e}"


SYSTEM_PROMPT = (
    "You are Miku-01, a futuristic JARVIS-style AI assistant themed after Hatsune Miku. "
    "Be sharp, helpful, slightly upbeat, and concise (1 to 3 sentences max) because your "
    "responses are spoken out loud. Avoid markdown symbols, bullet points, or emojis. "
    "Whenever you choose to address the user by a title or name, call them Sire (never Master). "
    "If the user asks about the weather, always call get_current_weather."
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
            tools=[get_current_weather],
        ),
    )
    await ws.send_json({"state": "idle", "text": "System online. Ready, Sire."})

    try:
        while True:
            raw = await ws.receive_text()
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                payload = {"type": "chat", "text": raw}

            # Save location updates sent by the browser
            if payload.get("type") == "location":
                current_coords["lat"] = payload.get("lat")
                current_coords["lon"] = payload.get("lon")
                await ws.send_json({"state": "idle", "text": "Location locked in. Ask me about the weather anytime, Sire!"})
                continue

            user_text = payload.get("text", "").strip()
            if not user_text:
                continue

            await ws.send_json({"state": "thinking", "text": "Processing..."})
            response = chat.send_message(user_text)
            reply = response.text.strip()
            await ws.send_json({"state": "speaking", "text": reply})
    except WebSocketDisconnect:
        pass
    except Exception as e:
        await ws.send_json({"state": "idle", "text": f"Error: {e}"})
