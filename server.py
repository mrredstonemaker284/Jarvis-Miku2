import os
import re
import json
import time
from datetime import datetime
import httpx
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from google import genai
from google.genai import types

app = FastAPI()
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

# Stores latest GPS coordinates per active connection
current_coords = {"lat": None, "lon": None}

# Fallback coordinates for Richmond, KY
DEFAULT_COORDS = {"lat": 37.7479, "lon": -84.2947}

# 10-minute in-memory weather cache to avoid hitting rate limits
weather_cache = {"data": None, "timestamp": 0, "lat": None, "lon": None}
CACHE_TTL = 600  # seconds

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
    """Fetches live weather with a 10-min cache, Open-Meteo primary, and wttr.in fallback."""
    lat = current_coords["lat"] if current_coords["lat"] is not None else DEFAULT_COORDS["lat"]
    lon = current_coords["lon"] if current_coords["lon"] is not None else DEFAULT_COORDS["lon"]
    now = time.time()

    # 1. Return cached weather if fresh and coordinates haven't changed much
    if (
        weather_cache["data"]
        and (now - weather_cache["timestamp"] < CACHE_TTL)
        and weather_cache["lat"] == round(lat, 2)
        and weather_cache["lon"] == round(lon, 2)
    ):
        return weather_cache["data"]

    # 2. Try Open-Meteo first
    try:
        url = (
            f"https://api.open-meteo.com/v1/forecast"
            f"?latitude={lat}&longitude={lon}"
            f"&current=temperature_2m,relative_humidity_2m,weather_code,wind_speed_10m"
            f"&temperature_unit=fahrenheit&wind_speed_unit=mph"
        )
        with httpx.Client(timeout=8.0) as http_client:
            r = http_client.get(url)
            r.raise_for_status()
            data = r.json()["current"]
        cond = WMO_CODES.get(data["weather_code"], "mixed conditions")
        result = (
            f"{data['temperature_2m']}°F, {cond}, "
            f"humidity {data['relative_humidity_2m']}%, wind {data['wind_speed_10m']} mph"
        )
        weather_cache.update({"data": result, "timestamp": now, "lat": round(lat, 2), "lon": round(lon, 2)})
        return result
    except Exception as e:
        print(f"OPEN-METEO ERROR (falling back to wttr.in): {repr(e)}")

    # 3. Fallback to wttr.in (free, no API key, avoids Open-Meteo shared-IP 429)
    try:
        wttr_url = f"https://wttr.in/{lat},{lon}?format=j1"
        with httpx.Client(timeout=8.0, headers={"User-Agent": "Miku01-Assistant/1.0"}) as http_client:
            r = http_client.get(wttr_url)
            r.raise_for_status()
            curr = r.json()["current_condition"][0]
        result = (
            f"{curr['temp_F']}°F, {curr['weatherDesc'][0]['value'].lower()}, "
            f"humidity {curr['humidity']}%, wind {curr['windspeedMiles']} mph"
        )
        weather_cache.update({"data": result, "timestamp": now, "lat": round(lat, 2), "lon": round(lon, 2)})
        return result
    except Exception as e:
        print(f"WTTR.IN ERROR: {repr(e)}")
        return f"Weather lookup failed on both providers: {repr(e)}"


def analyze_intent(raw_text: str) -> tuple[str, str]:
    """
    Zero-credit middle-man checkpoint.
    Detects intent locally and rewrites the prompt into a minimal, accurate command
    so the Gemini API uses the fewest possible tokens.
    """
    text = raw_text.strip()
    lower = text.lower()

    filler_patterns = [
        r"\b(hey|hi|hello|yo)\s+miku(-01)?[,!\s]*",
        r"\b(can|could|would)\s+you\s+(please\s+)?(tell\s+me|check|give\s+me|let\s+me\s+know)\s+",
        r"\b(please|um|uh|like|actually|just|kind\s+of|sort\s+of)\b",
    ]
    cleaned = text
    for pat in filler_patterns:
        cleaned = re.sub(pat, " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.!?")

    if re.search(r"\b(weather|temperature|temp|forecast|rain|snow|humid|wind|outside)\b", lower):
        live_weather = get_current_weather()
        return (
            "weather",
            f"Report this live weather briefly in character: {live_weather}",
        )

    if re.search(r"\b(what\s+time|current\s+time|what\s+day|today's\s+date)\b", lower):
        now_str = datetime.now().strftime("%A, %B %d, %Y, %I:%M %p")
        return (
            "time",
            f"State the current time briefly in character: {now_str}",
        )

    return ("general", cleaned if cleaned else text)


SYSTEM_PROMPT = (
    "You are Miku-01, a futuristic JARVIS-style AI assistant themed after Hatsune Miku. "
    "Be sharp, helpful, slightly upbeat, and concise (1 to 3 sentences max) because your "
    "responses are spoken out loud. Avoid markdown symbols, bullet points, or emojis. "
    "Whenever you choose to address the user by a title or name, call them Sire (never Master)."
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
    await ws.send_json({"state": "idle", "text": "System online. Ready, Sire."})

    try:
        while True:
            raw = await ws.receive_text()
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                payload = {"type": "chat", "text": raw}

            if payload.get("type") == "location":
                current_coords["lat"] = payload.get("lat")
                current_coords["lon"] = payload.get("lon")
                await ws.send_json(
                    {"state": "idle", "text": "Location locked in. Ask me about the weather anytime, Sire!"}
                )
                continue

            user_text = payload.get("text", "").strip()
            if not user_text:
                continue

            await ws.send_json({"state": "thinking", "text": "Processing..."})

            intent, optimized_prompt = analyze_intent(user_text)
            print(f"[INTENT={intent}] {user_text!r} -> {optimized_prompt!r}")

            response = chat.send_message(optimized_prompt)
            reply = response.text.strip()
            await ws.send_json({"state": "speaking", "text": reply})
    except WebSocketDisconnect:
        pass
    except Exception as e:
        await ws.send_json({"state": "idle", "text": f"Error: {e}"})
        await ws.send_json({"state": "idle", "text": f"Error: {e}"})
