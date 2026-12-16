import json
import math
import urllib.parse
import pandas as pd
import requests
import streamlit as st

HEADERS = {"User-Agent": "DermaCheckAI/1.0 (student project)"}
OVERPASS_URLS = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
)


def haversine(la1: float, lo1: float, la2: float, lo2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(la1), math.radians(la2)
    dp, dl = p2 - p1, math.radians(lo2 - lo1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def build_google_maps_url(name: str, lat: float, lon: float) -> str:
    """Build a direct Google Maps link pinned to the hospital's exact coordinates."""
    # Using lat,lon ensures Google Maps drops a pin at the exact location even for unnamed clinics
    query = f"{lat},{lon}"
    return f"https://www.google.com/maps/search/?api=1&query={urllib.parse.quote(query)}"


@st.cache_data(ttl=3600, show_spinner=False)
def geocode_place(place: str):
    """Resolve a town or city name to (lat, lon) via Nominatim."""
    q_place = place.strip()
    for query in ([q_place, f"{q_place}, India"] if "," not in q_place else [q_place]):
        res = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": query, "format": "json", "limit": 1},
            headers=HEADERS,
            timeout=20,
        )
        res.raise_for_status()
        raw = res.text.lstrip()
        data = json.loads(raw) if raw.startswith("[") else []
        if data:
            return float(data[0]["lat"]), float(data[0]["lon"])
    return None


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_nearby_hospitals(lat: float, lon: float, radius_km: int):
    """Query Overpass API for hospitals and skin clinics within radius_km."""
    rad_m = radius_km * 1000
    query = (
        f"[out:json][timeout:25];("
        f'node["amenity"~"hospital|clinic"](around:{rad_m},{lat},{lon});'
        f'way["amenity"~"hospital|clinic"](around:{rad_m},{lat},{lon});'
        f");out center 50;"
    )

    data = None
    for url in OVERPASS_URLS:
        try:
            res = requests.post(url, data={"data": query}, headers=HEADERS, timeout=15)
            raw = res.text.lstrip()
            if res.status_code == 200 and raw.startswith("{"):
                data = json.loads(raw)
                break
        except Exception:
            data = None

    if data is None:
        return None

    rows = []
    for el in data.get("elements", []):
        tags = el.get("tags", {})
        la = el.get("lat") or el.get("center", {}).get("lat")
        lo = el.get("lon") or el.get("center", {}).get("lon")
        if la is None or lo is None:
            continue

        name = tags.get("name", "(Unnamed clinic / hospital)")
        specialty = tags.get("healthcare:speciality", "")
        phone = tags.get("phone") or tags.get("contact:phone", "")
        addr_parts = [tags.get("addr:street", ""), tags.get("addr:city", "")]
        address = ", ".join(p for p in addr_parts if p)

        rows.append({
            "Hospital": name,
            "Type": "Dermatology" if "dermatology" in specialty.lower() else tags.get("amenity", "hospital").title(),
            "Address": address or "-",
            "Phone": phone or "-",
            "Distance (km)": round(haversine(lat, lon, la, lo), 1),
            "Map": build_google_maps_url(name, la, lo),
            "lat": la,
            "lon": lo,
        })

    if not rows:
        return pd.DataFrame()

    return pd.DataFrame(rows).sort_values("Distance (km)").reset_index(drop=True)


def render_hospital_finder(default_town: str = ""):
    st.subheader("Hospital finder")
    place = st.text_input(
        "Town or city",
        value=default_town,
        placeholder="Enter your nearest town or city",
    )
    radius = st.slider("Search radius (km)", 5, 50, 15)

    if st.button("Find hospitals", type="primary") and place.strip():
        with st.spinner("Searching nearby hospitals..."):
            try:
                coords = geocode_place(place)
                if coords is None:
                    st.warning("Place not found. Try a bigger town name.")
                    return

                lat, lon = coords
                df = fetch_nearby_hospitals(lat, lon, radius)

                if df is None:
                    st.warning("The map server is busy or timed out. Try a smaller search radius (10–20 km) or try again.")
                    return

                if df.empty:
                    st.warning("No hospitals found in OpenStreetMap for this area. Try a larger radius.")
                    return

                st.map(df[["lat", "lon"]])

                st.dataframe(
                    df[["Hospital", "Type", "Distance (km)", "Phone", "Address", "Map"]],
                    column_config={
                        "Map": st.column_config.LinkColumn(
                            "Google Maps",
                            help="Open exact location in Google Maps",
                            display_text="Open in Maps ↗",
                        ),
                    },
                    hide_index=True,
                    use_container_width=True,
                )

                st.caption(
                    "Click **Open in Maps ↗** on any row to get turn-by-turn directions in Google Maps. "
                    "Data comes from OpenStreetMap and may be incomplete—call ahead to confirm dermatology availability."
                )
            except Exception as e:
                st.error(f"The hospital search failed. Please try again later. ({e})")
