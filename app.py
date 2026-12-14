import os
import json
import requests
import gradio as gr
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")
weather_api_key = os.getenv("WEATHER_API_KEY") or os.getenv("OPENWEATHER_API_KEY")

if not groq_api_key:
    raise ValueError("Missing GROQ_API_KEY in environment variables.")
if not weather_api_key:
    raise ValueError("Missing WEATHER_API_KEY in environment variables.")

client = Groq(api_key=groq_api_key)
MODEL_NAME = "openai/gpt-oss-120b"


def get_weather(location: str) -> dict:
    """Fetch current weather for a given city using OpenWeatherMap."""
    base_url = "https://openweathermap.org"
    params = {
        "q": location.strip(),
        "units": "metric",
        "appid": weather_api_key,
    }
    try:
        response = requests.get(base_url, params=params, timeout=15)
        data = response.json()
    except requests.RequestException as e:
        return {"error": f"Network error: {str(e)}"}

    if data.get("cod") == 200:
        return {
            "location": data.get("name", location),
            "temperature_c": data["main"]["temp"],
            "description": data["weather"][0]["description"],
        }
    return {"error": data.get("message", "City not found")}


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
        return "Please ask about the weather in a city, e.g., What's the weather in Mumbai?"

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
            return final_response.choices[0].message.content or ""

        return response_message.content or ""

    except Exception as e:
        return f"Error details: {str(e)}"


app = gr.Interface(
    fn=ask_weather,
    inputs=gr.Textbox(label="Ask Weather", placeholder="What's the weather in Mumbai?"),
    outputs=gr.Textbox(label="Weather Report"),
    title="AI Weather Assistant",
    examples=[["What's the weather in Mumbai?"], ["How is the weather in Hyderabad today?"]],
)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    app.launch(server_name="0.0.0.0", server_port=port)
