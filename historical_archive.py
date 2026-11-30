"""Key-free, date-specific space-weather archives. Never substitute today's data.

Each source loads independently so a delayed or unavailable archive cannot hide
the others. Missing/flagged measurements remain null, including on exported data.
"""
import csv
import io
import math
import re
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone

import requests
from flask import Blueprint, jsonify, request

archive = Blueprint('archive', __name__)
NOAA = 'https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes'
LEGACY = 'https://www.ncei.noaa.gov/data/goes-space-environment-monitor/access/science/xrs'
REPORTS = 'https://www.ngdc.noaa.gov/stp/space-weather/swpc-products/daily_reports'
FLARES = f'{NOAA}/multi/l2/data/xrsf-l2-flrpt_science/csv/'
HAPI = 'https://cdaweb.gsfc.nasa.gov/hapi'
DONKI = 'https://ccmc.gsfc.nasa.gov/DONKI/WS/get'
SOURCES = {
    'xray': ('NOAA GOES X-ray Sensor', 'https://www.ncei.noaa.gov/products/goes-r-extreme-ultraviolet-xray-irradiance', 'One-minute science averages · 1995 onward, with gaps. Invalid and interpolated samples are excluded. Science calibration can differ from operational flare classes.'),
    'kp': ('GFZ planetary Kp', 'https://kp.gfz.de/en/data', 'Three-hour planetary index · 1932 onward · CC BY 4.0. Recent values may be preliminary.'),
    'omni': ('NASA OMNI / CDAWeb', 'https://omniweb.gsfc.nasa.gov/', 'Hourly solar wind, Dst and >10 MeV proton flux · 1963 onward. Availability varies by instrument; recent data are delayed. Dst originates at WDC Kyoto.'),
    'flares': ('NOAA GOES flare catalog', FLARES, 'Science flare detections · 1995 onward. Peak times determine the selected day. Region associations are unavailable for some flares.'),
    'events': ('NASA CCMC DONKI', 'https://ccmc.gsfc.nasa.gov/tools/DONKI/', 'Selected CMEs, particle events, shocks and storms · 2010 onward. An event catalog, not an exhaustive record of all activity.'),
    'reports': ('NOAA / USAF daily reports', REPORTS, 'Original daily reports and region snapshots. Issue dates and observation windows are preserved; forecasts in these documents were issued at that time.'),
}

# Bounded, in-process cache; NOAA yearly CSVs and daily NetCDF files are reused.
_cache = OrderedDict()
_cache_lock = threading.Lock()
_netcdf_lock = threading.Lock()  # The underlying NetCDF/HDF5 libraries are not thread-safe.
_cache_bytes = 0
_MAX_CACHE = 40 * 1024 * 1024


class Unavailable(Exception):
    pass


def fetch(url, params=None):
    global _cache_bytes
    key = (url, tuple(sorted((params or {}).items())))
    with _cache_lock:
        item = _cache.get(key)
        if item and item[0] > time.monotonic():
            _cache.move_to_end(key)
            return item[1]
        if item:
            _cache_bytes -= len(_cache.pop(key)[1])
    with requests.get(url, params=params, timeout=(8, 30), stream=True,
                      headers={'User-Agent': 'WTUS-SpaceWeather-Archive/1.0'}) as response:
        if response.status_code == 404:
            raise Unavailable('No archived record was found for this date.')
        response.raise_for_status()
        chunks, size = [], 0
        for chunk in response.iter_content(65536):
            size += len(chunk)
            if size > 8 * 1024 * 1024:
                raise Unavailable('This archive file exceeds the supported download size.')
            chunks.append(chunk)
        body = b''.join(chunks)
    with _cache_lock:
        if key in _cache:
            _cache_bytes -= len(_cache.pop(key)[1])
        while _cache and _cache_bytes + len(body) > _MAX_CACHE:
            _cache_bytes -= len(_cache.popitem(last=False)[1][1])
        _cache[key] = (time.monotonic() + 1800, body)
        _cache_bytes += len(body)
    return body


def fetch_json(url, params=None):
    import json
    return json.loads(fetch(url, params))


def day_arg(value):
    if not re.fullmatch(r'\d{4}-\d{2}-\d{2}', value or ''):
        raise ValueError('Choose a date in YYYY-MM-DD format.')
    day = date.fromisoformat(value)
    if day < date(1932, 1, 1) or day > datetime.now(timezone.utc).date():
        raise ValueError('Choose a date between 1932 and today (UTC).')
    return day


def finite(value, fill=None):
    try:
        number = float(value)
        if not math.isfinite(number) or (fill is not None and number == float(fill)):
            return None
        return number
    except (ValueError, TypeError):
        return None


def iso(value):
    return value.strip().replace(' ', 'T').rstrip('Z') + 'Z' if value else None


def region_id(value, day):
    """NOAA reports truncate region numbers to four digits after the 2002 wrap."""
    number = finite(value)
    if not number or number < 1:
        return None
    number = int(number)
    return number + 10000 if number < 10000 and day >= date(2002, 6, 15) else number


def result(name, data=None, status='ok', message=None, **extra):
    title, url, coverage = SOURCES[name]
    return dict(source=name, title=title, url=url, coverage=coverage,
                status=status, message=message, data=data if data is not None else [], **extra)


def load_kp(day):
    payload = fetch_json('https://kp.gfz.de/app/json/', {
        'start': f'{day}T00:00:00Z', 'end': f'{day}T23:59:59Z', 'index': 'Kp'})
    records = []
    flags = payload.get('status', [])
    for i, (stamp, value) in enumerate(zip(payload.get('datetime', []), payload.get('Kp', []))):
        value = finite(value)
        if stamp[:10] == str(day) and value is not None and 0 <= value <= 9:
            records.append({'time': stamp, 'kp': value, 'quality': flags[i] if isinstance(flags, list) and i < len(flags) else 'unspecified'})
    return result('kp', records, status='ok' if records else 'unavailable', cadence='3 hours')


OMNI_FIELDS = {'ABS_B1800': 'bt', 'BZ_GSM1800': 'bz', 'N1800': 'density',
               'V1800': 'speed', 'PR-FLX_101800': 'protons', 'R1800': 'sunspots',
               'F10_INDEX1800': 'f107', 'DST1800': 'dst', 'AE1800': 'ae'}


def parse_hapi(payload, fields, day):
    params = payload.get('parameters', [])
    records = []
    for row in payload.get('data', []):
        if not row or str(row[0])[:10] != str(day):
            continue
        record = {'time': row[0]}
        for i, param in enumerate(params):
            if param['name'] in fields and i < len(row):
                record[fields[param['name']]] = finite(row[i], param.get('fill'))
        records.append(record)
    return records


def load_omni(day):
    if day < date(1963, 1, 1):
        raise Unavailable('OMNI starts in 1963. Other archives may still cover this day.')
    payload = fetch_json(f'{HAPI}/data', {'id': 'OMNI2_H0_MRG1HR',
        'parameters': ','.join(OMNI_FIELDS), 'time.min': f'{day}T00:00:00Z',
        'time.max': f'{day + timedelta(days=1)}T00:00:00Z', 'format': 'json', 'include': 'header'})
    if payload.get('status', {}).get('code', 1200) not in (1200, 1201):
        raise Unavailable('OMNI has not published measurements for this date, or the archive is temporarily unavailable.')
    rows = parse_hapi(payload, OMNI_FIELDS, day)
    valid = any(any(r.get(v) is not None for v in OMNI_FIELDS.values()) for r in rows)
    return result('omni', rows, status='ok' if valid else 'unavailable', cadence='1 hour',
                  fields=[{'name': OMNI_FIELDS[p['name']], 'description': p.get('description'), 'units': p.get('units')} for p in payload.get('parameters', []) if p['name'] in OMNI_FIELDS],
                  message=None if valid else 'No valid hourly measurements have been published for this date.')


def satellite_candidates(day):
    periods = [(19, '2025-04-04', '2100-01-01'), (16, '2017-02-07', '2025-04-07'),
               (18, '2022-06-17', '2100-01-01'), (15, '2010-09-01', '2020-03-04'),
               (14, '2009-09-01', '2020-03-04'), (10, '1998-07-01', '2009-12-01'),
               (12, '2003-01-01', '2010-08-01'), (8, '1995-01-01', '2003-06-30'),
               (11, '2000-07-01', '2011-12-31'), (13, '2010-05-01', '2017-12-31'),
               (9, '1996-04-01', '1998-07-31')]
    return [sat for sat, start, end in periods if start <= str(day) <= end][:3]


def parse_xray(body, day):
    from netCDF4 import Dataset, num2date
    import numpy as np
    rows = []
    with _netcdf_lock, Dataset('archive', memory=body) as ds:
        clock = ds['time']
        times = num2date(clock[:], clock.units, only_use_cftime_datetimes=False)
        channels = {}
        for band in ('xrsa', 'xrsb'):
            values = np.ma.filled(ds[f'{band}_flux'][:], np.nan)
            flag_name = f'{band}_flag' if f'{band}_flag' in ds.variables else f'{band}_flags'
            flags = np.ma.filled(ds[flag_name][:], 255)
            channels[band] = [float(v) if flag == 0 and math.isfinite(float(v)) and v > 0 else None for v, flag in zip(values, flags)]
        for i, stamp in enumerate(times):
            if stamp.strftime('%Y-%m-%d') == str(day):
                rows.append({'time': stamp.strftime('%Y-%m-%dT%H:%M:%SZ'),
                             'short': channels['xrsa'][i], 'long': channels['xrsb'][i]})
    return rows


def load_xray(day):
    if day < date(1995, 1, 1):
        raise Unavailable('The GOES science archive used here starts in 1995.')
    failures = []
    for sat in satellite_candidates(day):
        root = f'{NOAA}/goes{sat}/l2/data' if sat >= 16 else f'{LEGACY}/goes{sat:02d}'
        directory = f'{root}/xrsf-l2-avg1m_science/{day:%Y/%m}/'
        try:
            listing = fetch(directory).decode('utf-8')
            names = re.findall(r'href="(sci_xrsf-l2-avg1m_g\d+_d' + day.strftime('%Y%m%d') + r'_v[\d-]+\.nc)"', listing)
            if not names:
                continue
            filename = max(names, key=lambda n: tuple(map(int, re.search(r'_v([\d-]+)', n)[1].split('-'))))
            url = directory + filename
            rows = parse_xray(fetch(url), day)
            if not any(r['long'] is not None or r['short'] is not None for r in rows):
                continue
            return result('xray', rows, satellite=f'GOES-{sat}', file_url=url, cadence='1 minute',
                          valid_samples=sum(r['long'] is not None for r in rows), expected_samples=1440)
        except (Unavailable, requests.RequestException, OSError, KeyError, ValueError) as exc:
            failures.append(exc)
    if any(isinstance(e, requests.RequestException) for e in failures):
        raise requests.RequestException('The GOES archive could not be reached.')
    raise Unavailable('No valid GOES science file is available for this date yet, or this day falls in an archive gap.')


def flare_rows(year):
    listing = fetch(FLARES).decode('utf-8')
    names = re.findall(r'href="(sci_xrsf-l2-flrpt_geo_y' + str(year) + r'_v[\d-]+\.csv)"', listing)
    if not names:
        raise Unavailable('No NOAA flare catalog has been published for this year.')
    filename = max(names, key=lambda n: tuple(map(int, re.search(r'_v([\d-]+)', n)[1].split('-'))))
    url = FLARES + filename
    # NOAA CSVs can contain CR-CR-LF newlines. splitlines removes blank records.
    rows = csv.DictReader(fetch(url).decode('utf-8-sig').splitlines())
    return rows, url


def parse_flares(rows, start, end, region=None, min_class='all'):
    output = []
    threshold = {'all': 0, 'C': 1e-6, 'M': 1e-5, 'X': 1e-4}[min_class]
    for row in rows:
        peak = row.get('time', '')
        if not str(start) <= peak[:10] <= str(end):
            continue
        number = region_id(row.get('active_region'), date.fromisoformat(peak[:10]))
        if region and number != region_id(region, date.fromisoformat(peak[:10])):
            continue
        flux = finite(row.get('xrsb_irrad'))
        if (flux or 0) < threshold:
            continue
        output.append({'id': row.get('flare_id'), 'time': iso(peak), 'start': iso(row.get('start_time')),
            'end': iso(row.get('end_time')), 'class': row.get('flare_class'), 'flux': flux,
            'region': number, 'satellite': row.get('xrsb_irrad_source'),
            'latitude': finite(row.get('flare_loc_swpc_hgs_lat')),
            'longitude': finite(row.get('flare_loc_swpc_hgs_lon')),
            'saturated': row.get('peak_saturated') == '1'})
    return sorted(output, key=lambda r: r['time'])


def load_flares(day):
    if day.year < 1995:
        raise Unavailable('The NOAA science flare catalog begins in 1995.')
    rows, url = flare_rows(day.year)
    return result('flares', parse_flares(rows, day, day), file_url=url)


def load_events(day):
    if day.year < 2010:
        raise Unavailable('DONKI event coverage begins in 2010; consult NOAA daily reports for earlier events.')
    def one(kind):
        try:
            payload = fetch_json(f'{DONKI}/{kind}', {'startDate': str(day), 'endDate': str(day)})
            if not isinstance(payload, list):
                raise ValueError('Unexpected catalog response')
            output = []
            for item in payload:
                stamp = item.get('startTime') or item.get('eventTime')
                if not stamp or stamp[:10] != str(day):
                    continue
                analysis = next((a for a in (item.get('cmeAnalyses') or []) if a.get('isMostAccurate')), {})
                output.append({'type': kind, 'time': iso(stamp),
                    'id': item.get('activityID') or item.get('gstID') or item.get('sepID') or item.get('activityId'),
                    'region': item.get('activeRegionNum'), 'location': item.get('sourceLocation'),
                    'speed': finite(analysis.get('speed')), 'note': item.get('note') or '',
                    'url': item.get('link'), 'instruments': [v.get('displayName') for v in (item.get('instruments') or [])]})
            return kind, output, None
        except (requests.RequestException, Unavailable, ValueError) as exc:
            return kind, [], type(exc).__name__
    with ThreadPoolExecutor(max_workers=4) as pool:
        groups = list(pool.map(one, ['CME', 'GST', 'SEP', 'IPS', 'HSS']))
    missing = [kind for kind, _, error in groups if error]
    rows = sorted([r for _, values, _ in groups for r in values], key=lambda r: r['time'])
    return result('events', rows, status='partial' if missing else 'ok', missing=missing,
                  message=f"Could not retrieve: {', '.join(missing)}." if missing else None)


def parse_regions(text, day):
    section = text.split('I.  Regions with Sunspots.', 1)
    if len(section) != 2:
        return []
    rows = []
    for line in section[1].split('IA.', 1)[0].splitlines():
        cells = line.split()
        if len(cells) >= 8 and cells[0].isdigit() and re.fullmatch(r'[NS]\d+[EW]\d+', cells[1]):
            rows.append(dict(region=region_id(cells[0], day), location=cells[1],
                area=finite(cells[3]), classification=cells[4], spots=finite(cells[6]), magnetic=' '.join(cells[7:])))
    return rows


def load_reports(day):
    definitions = [('solar_region_summaries', 'SRS', 'Solar region summary'),
                   ('reports_solar_geophysical_activity', 'RSGA', 'Solar & geophysical activity'),
                   ('solar_event_reports', 'events', 'Solar and radio event log')]
    def one(definition):
        directory, suffix, title = definition
        url = f'{REPORTS}/{directory}/{day:%Y/%m}/{day:%Y%m%d}{suffix}.txt'
        try:
            body = fetch(url).decode('utf-8', errors='replace')
            if ':Product:' not in body and ':Issued:' not in body:
                raise Unavailable('Invalid report')
            return dict(type=suffix, title=title, url=url, text=body, status='ok')
        except Unavailable:
            return dict(type=suffix, title=title, url=url, text=None, status='unavailable')
        except requests.RequestException:
            return dict(type=suffix, title=title, url=url, text=None, status='error')
    with ThreadPoolExecutor(max_workers=3) as pool:
        documents = list(pool.map(one, definitions))
    srs = next((r['text'] for r in documents if r['type'] == 'SRS' and r['text']), '')
    issue = re.search(r'^:Issued:\s*(.+)', srs, re.M)
    return result('reports', documents, regions=parse_regions(srs, day),
        issued=issue[1].strip() if issue else None,
        status='ok' if all(r['status'] == 'ok' for r in documents) else 'partial',
        message='Reports retain their original observation windows; the region summary is an issue-time snapshot.')


LOADERS = {'xray': load_xray, 'kp': load_kp, 'omni': load_omni,
           'flares': load_flares, 'events': load_events, 'reports': load_reports}


@archive.get('/api/archive/<source>')
def archive_day(source):
    if source not in LOADERS:
        return jsonify(error='Unknown archive source.'), 404
    try:
        day = day_arg(request.args.get('date'))
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    try:
        payload = LOADERS[source](day)
    except Unavailable as exc:
        payload = result(source, status='unavailable', message=str(exc))
    except (requests.RequestException, ValueError, KeyError, OSError, ImportError):
        payload = result(source, status='error', message='This archive could not be read. Please retry in a moment.')
    payload['date'] = str(day)
    payload['retrieved_at'] = datetime.now(timezone.utc).isoformat()
    return jsonify(payload)


@archive.get('/api/archive-search')
def archive_search():
    try:
        start = day_arg(request.args.get('start'))
        end = day_arg(request.args.get('end'))
        if start > end or (end - start).days + 1 > 366:
            raise ValueError('Choose an ordered date range of up to one year (366 days).')
        if start.year < 1995:
            raise ValueError('Flare and active-region searches start in 1995.')
        region = request.args.get('region', '').strip()
        if region and not re.fullmatch(r'\d{1,5}', region):
            raise ValueError('Enter a NOAA active-region number, such as 13664 or 3664.')
        minimum = request.args.get('class', 'all')
        if minimum not in ('all', 'C', 'M', 'X'):
            raise ValueError('Choose a valid minimum flare class.')
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    output, sources, missing = [], [], []
    for year in range(start.year, end.year + 1):
        try:
            rows, url = flare_rows(year)
            output.extend(parse_flares(rows, start, end, region, minimum))
            sources.append(url)
        except (Unavailable, requests.RequestException, ValueError):
            missing.append(year)
    return jsonify(data=sorted(output, key=lambda r: r['time'], reverse=True), sources=sources,
                   status='partial' if missing else 'ok', missing_years=missing,
                   start=str(start), end=str(end), region=region or None)


@archive.get('/api/historical/goes-xray')
def legacy_xray_range():
    """Preserve the previous endpoint's series shape using verified NOAA files."""
    try:
        start = day_arg(request.args.get('start'))
        end = day_arg(request.args.get('end'))
        if start > end or (end - start).days >= 11:
            raise ValueError('Choose an ordered range of at most 11 inclusive days.')
    except ValueError as exc:
        return jsonify(error=str(exc), data=[]), 400

    def one(day):
        try:
            payload = load_xray(day)
            return day, payload, None
        except (Unavailable, requests.RequestException, ValueError, KeyError, OSError, ImportError):
            return day, None, 'No valid archive could be retrieved for this date.'

    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(one, days))
    records, sources, missing = [], [], []
    for day, payload, error in results:
        if error:
            missing.append(str(day))
        else:
            sources.append({'date': str(day), 'satellite': payload['satellite'], 'url': payload['file_url']})
            records.extend({'t': r['time'], 'xrs_long': r['long'], 'xrs_short': r['short']} for r in payload['data'])
    return jsonify(data=records, sources=sources, missing_dates=missing,
                   status='partial' if missing else 'ok')
