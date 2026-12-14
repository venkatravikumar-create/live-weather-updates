import os
import json
import requests
import gradio as gr
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
WEATHER_API_KEY = os.getenv("WEATHER_API_KEY") or os.getenv("OPENWEATHER_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("Missing GROQ_API_KEY in environment variables.")
if not WEATHER_API_KEY:
    raise ValueError("Missing WEATHER_API_KEY or OPENWEATHER_API_KEY in environment variables.")

client = Groq(api_key=GROQ_API_KEY)
MODEL_NAME = "openai/gpt-oss-120b"


def get_weather(location: str) -> dict:
    """Get the current weather for a given city location."""
    host = "api.openweathermap.org"
    path = "/data/2.5/weather"
    url = f"https://{host}{path}"
    params = {
        "q": location.strip(),
        "units": "metric",
        "appid": WEATHER_API_KEY,
    }
    try:
        response = requests.get(url, params=params, timeout=15)
        if response.status_code == 200:
            data = response.json()
            return {
                "location": data.get("name", location),
                "temperature_c": data["main"]["temp"],
                "description": data["weather"][0]["description"],
            }
        return {"error": f"OpenWeatherMap returned {response.status_code}: {response.text}"}
    except Exception as e:
        return {"error": f"Request failed: {str(e)}"}


tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "City name like Mumbai, London",
                    }
                },
                "required": ["location"],
            },
        },
    }
]


def ask_weather(query: str) -> str:
    if not query.strip():
        return "Please enter a city or weather question, e.g., What's the weather in Mumbai?"

    messages = [
        {
            "role": "system",
            "content": "You are a weather assistant. Use get_weather function when asked about weather.",
        },
        {"role": "user", "content": query.strip()},
    ]

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )

        response_message = response.choices[0].message

        if response_message.tool_calls:
            tool_call = response_message.tool_calls[0]
            arguments = json.loads(tool_call.function.arguments)
            location = arguments.get("location", "")
            weather_data = get_weather(location)

            messages.append(
                {
                    "role": "assistant",
                    "content": response_message.content or "",
                    "tool_calls": [
                        {
                            "id": tool_call.id,
                            "type": "function",
                            "function": {
                                "name": tool_call.function.name,
                                "arguments": tool_call.function.arguments,
                            },
                        }
                    ],
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(weather_data),
                }
            )

            final_response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
            )
            return final_response.choices[0].message.content or "No response returned."

        return response_message.content or "No response returned."

    except Exception as e:
        return f"Error: {str(e)}"


app = gr.Interface(
    fn=ask_weather,
    inputs=gr.Textbox(label="Ask Weather", placeholder="What's the weather in Mumbai?"),
    outputs=gr.Textbox(label="Weather Report"),
    title="AI Weather Assistant",
    examples=[["What's the weather in Mumbai?"], ["What's the weather in Hyderabad?"]],
)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    app.launch(server_name="0.0.0.0", server_port=port)
