Weather Assistant

A conversational weather app that answers natural-language weather questions using live city data. Type a prompt like "What's the weather in Hyderabad?" to get current temperature and conditions.
Live App: (https://live-weather-updates-mxlm.onrender.com)
(Hosted on Render's free tier, so it may take ~30 seconds to wake up on the first visit.)

How It Works

• Groq (openai/gpt-oss-120b) extracts the city name from your prompt using function calling.
• OpenWeatherMap API fetches real-time temperature and weather conditions.
• Gradio runs the web interface.

Run Locally

1. Clone the repo and install packages:bash
git clone YOUR_GITHUB_URL
cd YOUR_REPO_NAME
pip install -r requirements.txt
Use code with caution.
2. Add your API keys:
Create a .env file in the project folder:env
GROQ_API_KEY=your_groq_api_key
WEATHER_API_KEY=your_openweathermap_api_key
Use code with caution.
3. Run the app:bash
python app.py
Use code with caution.
Open http://127.0.0.1:7860 in your browser.
