import os
import json
import requests
import gradio as gr
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
client = Groq(api_key=GROQ_API_KEY)


def get_weather(location):
    """Get the current weather for a given city location."""
    api_key = os.getenv("OPENWEATHER_API_KEY") or os.getenv("WEATHER_API_KEY")
    # Notice the full API path below:
    url = "https://openweathermap.org"
    params = {
        "q": location,
        "units": "metric",
        "appid": api_key,
    }
    response = requests.get(url, params=params, timeout=15)

    if response.status_code == 200:
        data = response.json()
        return {
            "location": data.get("name", location),
            "temperature": data["main"]["temp"],
            "description": data["weather"][0]["description"],
        }
    else:
        return {"error": f"City not found (Status {response.status_code})"}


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
        return "Please enter a city or weather question."

    messages = [
        {
            "role": "system",
            "content": "You are a weather assistant. Use get_weather function when asked about weather.",
        },
        {"role": "user", "content": query.strip()},
    ]

    try:
        response = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )

        response_message = response.choices[0].message

        if response_message.tool_calls:
            tool_call = response_message.tool_calls[0]
            arguments = json.loads(tool_call.function.arguments)
            location = arguments["location"]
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
                model="openai/gpt-oss-120b",
                messages=messages,
            )
            return final_response.choices[0].message.content or "No response returned."
        else:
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
