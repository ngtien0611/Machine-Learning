"""Download a reproducible multi-city daily weather dataset from Open-Meteo."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
OUTPUT_PATH = ROOT / "data" / "weather_forecast_daily.csv"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
DAILY_FIELDS = (
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "weather_code",
    "wind_speed_10m_max",
)

# Diverse climates provide a better teaching sample than a single city.
CITIES = [
    ("Hanoi", "Vietnam", 21.0285, 105.8542),
    ("Ho Chi Minh City", "Vietnam", 10.8231, 106.6297),
    ("Da Nang", "Vietnam", 16.0544, 108.2022),
    ("Bangkok", "Thailand", 13.7563, 100.5018),
    ("Singapore", "Singapore", 1.3521, 103.8198),
    ("Tokyo", "Japan", 35.6762, 139.6503),
    ("Manila", "Philippines", 14.5995, 120.9842),
    ("Delhi", "India", 28.6139, 77.2090),
    ("Dubai", "United Arab Emirates", 25.2048, 55.2708),
    ("London", "United Kingdom", 51.5072, -0.1276),
    ("Paris", "France", 48.8566, 2.3522),
    ("New York", "United States", 40.7128, -74.0060),
    ("Los Angeles", "United States", 34.0522, -118.2437),
    ("Toronto", "Canada", 43.6532, -79.3832),
    ("Sydney", "Australia", -33.8688, 151.2093),
    ("Melbourne", "Australia", -37.8136, 144.9631),
    ("Sao Paulo", "Brazil", -23.5505, -46.6333),
    ("Nairobi", "Kenya", -1.2921, 36.8219),
    ("Cape Town", "South Africa", -33.9249, 18.4241),
    ("Mexico City", "Mexico", 19.4326, -99.1332),
]


def main() -> None:
    end_date = date.today() - timedelta(days=6)
    frames = []
    with requests.Session() as session:
        existing_cities = set()
        if OUTPUT_PATH.exists():
            existing = pd.read_csv(OUTPUT_PATH, parse_dates=["date"])
            existing_cities = set(existing["city"].dropna().unique())
            if existing_cities:
                frames.append(existing.drop(columns=["target_temperature_2m_max"], errors="ignore"))

        new_cities = [city for city in CITIES if city[0] not in existing_cities]
        if new_cities:
            params = {
                "latitude": ",".join(str(city[2]) for city in new_cities),
                "longitude": ",".join(str(city[3]) for city in new_cities),
                "start_date": "2018-01-01",
                "end_date": end_date.isoformat(),
                "daily": ",".join(DAILY_FIELDS),
                "timezone": "auto",
            }
            response = session.get(ARCHIVE_URL, params=params, timeout=120)
            response.raise_for_status()
            payload = response.json()
            locations = payload if isinstance(payload, list) else [payload]
            if len(locations) != len(new_cities):
                raise RuntimeError(f"Archive returned {len(locations)} locations for {len(new_cities)} requests.")

            for index, (city, location) in enumerate(zip(new_cities, locations), start=1):
                name, country, latitude, longitude = city
                frame = pd.DataFrame(location["daily"]).rename(columns={"time": "date"})
                frame["city"] = name
                frame["country"] = country
                frame["latitude"] = latitude
                frame["longitude"] = longitude
                frames.append(frame)
                print(f"[{index}/{len(new_cities)}] {name}: {len(frame):,} daily records")
        else:
            print("All configured cities are already in the local dataset.")

    if not frames:
        raise SystemExit("No city data was downloaded.")

    data = pd.concat(frames, ignore_index=True)
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data = data.sort_values(["city", "date"]).reset_index(drop=True)
    grouped = data.groupby("city")
    data["target_date"] = grouped["date"].shift(-1)
    data["target_temperature_2m_max"] = grouped["temperature_2m_max"].shift(-1)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUTPUT_PATH, index=False, date_format="%Y-%m-%d")

    print(f"\nSaved {len(data):,} rows / {data['city'].nunique()} cities to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
