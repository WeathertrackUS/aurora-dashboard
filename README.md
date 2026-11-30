# 🌌 Aurora Dashboard

A real-time aurora monitoring dashboard that displays current space weather conditions including solar wind parameters, Kp-index, and NOAA geomagnetic storm scales.

## Features

- **Real-time Solar Wind Data**
  - Wind Speed (km/s)
  - Particle Density (p/cm³)
  - Temperature (K)

- **Interplanetary Magnetic Field (IMF)**
  - Bt (Total magnetic field strength)
  - Bz (North-South component - critical for aurora predictions)
  - Bx and By components

- **Geomagnetic Activity Indicators**
  - Planetary Kp Index (0-9 scale)
  - Visual Kp indicator bars
  - NOAA G-Scale (Geomagnetic Storm Scale)

- **Aurora Likelihood Assessment**
  - Real-time calculation based on current conditions
  - Overall condition status (Poor/Fair/Good/Excellent)

- **System Alert Banner**
  - Display important notices about known issues or maintenance
  - Easily configurable via `alert_config.json`
  - Multiple alert types (info, warning, error, success)
  - User-dismissible alerts with persistent state

## Installation

1. Install required packages:
```powershell
pip install -r requirements.txt
```

## Usage

1. Start the dashboard:
```powershell
python aurora.py
```

2. Open your browser to:
```
http://localhost:5000
```

The dashboard will automatically refresh every 60 seconds with the latest data.

## Historical Data archive

Open `/historical` to explore a UTC day, or share a link such as
`/historical?date=2024-05-10`. The initial example is the May 2024 storm.
Previous/next-day controls, notable-event shortcuts, linked chart zoom, an event
timeline, original daily reports, and a JSON download are included. The flare
explorer searches up to 366 inclusive days by date, minimum flare class, and NOAA
active-region number (for example, 13664 or the abbreviated 3664).

The archive uses public endpoints without API keys:

| Record | Provider | Coverage used here |
| --- | --- | --- |
| One-minute GOES X-ray flux, both channels | NOAA NCEI GOES science NetCDF | 1995 onward, with instrument gaps |
| Flare detections, timing, and region associations | NOAA GOES science flare catalog | 1995 onward |
| Three-hour planetary Kp | GFZ, CC BY 4.0 | 1932 onward |
| Hourly solar wind, IMF, Dst, energetic protons, sunspot number, F10.7 | NASA OMNI / CDAWeb; Dst from WDC Kyoto | 1963 onward; channel coverage varies |
| CMEs, particle events, storms, shocks, high-speed streams | NASA CCMC DONKI public web services | 2010 onward; selected events |
| Region snapshots, activity reports, solar/radio event logs | NOAA / USAF reports archived at NCEI | Varies by report and date |

Publication delays and instrument gaps are shown explicitly. Missing or flagged
measurements remain null; current readings are never substituted for an archived
day. GOES science calibration can differ from operational flare classifications.
OMNI plots use hourly measurements, not reconstructed minute-level values.
Reports retain their original issue dates, observation windows, and forecasts.
Active regions are solar regions; these records do not establish local aurora
visibility. Helioviewer opens at the selected day's noon UTC for image exploration.

The implementation is in `historical_archive.py`, `templates/historical.html`,
`static/historical.js`, and `static/historical.css`. Install the updated
`requirements.txt` (including `netCDF4`) and restart the application after updating.
Source downloads have timeouts, an 8 MiB per-response limit, and a 40 MiB bounded
in-process cache with a 30-minute lifetime. Each source loads independently.

Run archive parser and endpoint checks with:

```powershell
python -m unittest discover -s tests -v
```

## System Alerts Configuration

The dashboard supports displaying system-wide alerts for communicating known issues or maintenance windows to users.

### Enabling/Disabling Alerts

Edit the `alert_config.json` file in the root directory:

```json
{
  "enabled": true,
  "message": "System maintenance scheduled for December 5th, 2025. Some features may be temporarily unavailable.",
  "type": "info",
  "dismissible": true
}
```

**Configuration Options:**
- `enabled` (boolean): Set to `true` to show the alert, `false` to hide it
- `message` (string): The message to display to users
- `type` (string): Alert style - `"info"`, `"warning"`, `"error"`, or `"success"`
- `dismissible` (boolean): Allow users to dismiss the alert

**Alert Types:**
- `info` - Blue banner for general information
- `warning` - Orange banner for warnings
- `error` - Red banner for critical issues
- `success` - Green banner for positive updates

**Note:** The alert configuration is checked every 5 minutes. Changes to `alert_config.json` will be reflected automatically without restarting the server.

## Data Sources

The interactive aurora map uses Leaflet with OpenStreetMap tiles; no map API key
is required. The basemap is styled for the dark dashboard, including Save View
and Copy View exports. Map data is © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright).
The public tile service is best-effort and subject to the
[OpenStreetMap tile usage policy](https://operations.osmfoundation.org/policies/tiles/);
keep browser caching and referrers enabled and do not bulk-download tiles.

Space weather data is sourced from NOAA Space Weather Prediction Center (SWPC):
- Solar Wind: https://services.swpc.noaa.gov/products/solar-wind/
- Kp Index: https://services.swpc.noaa.gov/products/noaa-planetary-k-index.json
- NOAA Scales: https://services.swpc.noaa.gov/products/noaa-scales.json

## Understanding the Data

### Solar Wind Speed
- **< 400 km/s**: Slow wind
- **400-500 km/s**: Normal
- **> 500 km/s**: Fast wind (favorable for auroras)

### Bz Component (IMF)
- **Negative values**: Favorable for auroras (allows solar wind to couple with Earth's magnetosphere)
- **< -5 nT**: Very favorable
- **Positive values**: Unfavorable (shields Earth)

### Kp Index
- **0-2**: Quiet
- **3-4**: Unsettled
- **5-6**: Minor to moderate storm (auroras visible at higher latitudes)
- **7-9**: Strong to extreme storm (auroras visible at mid-latitudes)

### NOAA G-Scale
- **G0**: No storm
- **G1**: Minor storm
- **G2**: Moderate storm
- **G3**: Strong storm
- **G4**: Severe storm
- **G5**: Extreme storm

## API Endpoint

The dashboard exposes a JSON API at `/api/aurora-data` that returns:
```json
{
  "solar_wind": {
    "time": "2025-11-11 23:00:00.000",
    "speed": 450.2,
    "density": 7.04,
    "temperature": 132935,
    "bt": 10.56,
    "bz": -2.5,
    "bx": 6.99,
    "by": -7.90
  },
  "kp_index": {
    "time": "2025-11-11 18:00:00.000",
    "kp": 3.33
  },
  "noaa_scales": {
    "g_scale": "0",
    "g_text": "none",
    ...
  },
  "aurora_likelihood": "Low - Visible near polar regions",
  "condition_status": "Fair",
  "timestamp": "2025-11-11T23:15:00.123456"
}
```

## License

Free to use and modify!
