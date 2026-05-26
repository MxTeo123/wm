import os
os.environ.pop("SSLKEYLOGFILE", None)

import requests
import pandas as pd

cities = ["New York", "London", "Tokyo", "Paris", "Berlin"]

geocoding_url = "https://geocoding-api.open-meteo.com/v1/search"
weather_url = "https://api.open-meteo.com/v1/forecast"

rows = []

for city in cities:
    geo_response = requests.get(
        geocoding_url,
        params={"name": city},
        timeout=10
    )

    geo_data = geo_response.json()

    if "results" not in geo_data:
        print(f"Nu am găsit orașul: {city}")
        continue

    first_result = geo_data["results"][0]

    lat = first_result["latitude"]
    lon = first_result["longitude"]

    weather_response = requests.get(
        weather_url,
        params={
            "latitude": lat,
            "longitude": lon,
            "current_weather": True
        },
        timeout=10
    )

    weather_data = weather_response.json()
    current_weather = weather_data["current_weather"]

    rows.append({
        "city": city,
        "latitude": lat,
        "longitude": lon,
        "temperature": current_weather["temperature"],
        "windspeed": current_weather["windspeed"],
        "winddirection": current_weather["winddirection"]
    })

df = pd.DataFrame(rows)
print(df)