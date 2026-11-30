"""Scientific parsing and date-boundary checks without live network dependencies."""
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

from flask import Flask
from netCDF4 import Dataset

import historical_archive as archive


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        app = Flask(__name__)
        app.register_blueprint(archive.archive)
        self.client = app.test_client()
        self.day = date(2024, 5, 10)

    def test_validates_dates_and_rejects_future(self):
        for value in ('2024-02-30', '2024-5-10', '1931-12-31', '2999-01-01', ''):
            with self.subTest(value=value):
                self.assertEqual(self.client.get('/api/archive/xray', query_string={'date': value}).status_code, 400)
        self.assertEqual(self.client.get('/api/archive/unknown?date=2024-05-10').status_code, 404)

    def test_hapi_preserves_zero_and_filters_fill_and_next_day(self):
        payload = {'parameters': [{'name': 'Time'}, {'name': 'DST1800', 'fill': '99999'},
                                 {'name': 'BZ_GSM1800', 'fill': '999.9'}],
                   'data': [['2024-05-10T00:30:00Z', 0, -12.5],
                            ['2024-05-10T01:30:00Z', 99999, 999.9],
                            ['2024-05-11T00:30:00Z', -20, 3]]}
        result = archive.parse_hapi(payload, archive.OMNI_FIELDS, self.day)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]['dst'], 0)
        self.assertEqual(result[0]['bz'], -12.5)
        self.assertIsNone(result[1]['dst'])
        self.assertIsNone(result[1]['bz'])

    def test_omni_requests_exclusive_next_midnight_and_metadata(self):
        with patch.object(archive, 'fetch_json', return_value={'parameters': [], 'data': []}) as fetch:
            archive.load_omni(self.day)
        params = fetch.call_args.args[1]
        self.assertEqual(params['time.min'], '2024-05-10T00:00:00Z')
        self.assertEqual(params['time.max'], '2024-05-11T00:00:00Z')
        self.assertEqual(params['include'], 'header')

    def test_kp_is_not_rescaled_or_zero_filtered(self):
        payload = {'datetime': ['2024-05-10T00:00:00Z', '2024-05-10T03:00:00Z'],
                   'Kp': [0, 8.667], 'status': ['def', 'pre']}
        with patch.object(archive, 'fetch_json', return_value=payload):
            result = archive.load_kp(self.day)
        self.assertEqual([r['kp'] for r in result['data']], [0, 8.667])
        self.assertEqual(result['data'][1]['quality'], 'pre')

    def test_flare_region_filter_and_cross_midnight_peak(self):
        rows = [dict(time='2024-05-10 00:03:00', start_time='2024-05-09 23:58:00',
                     end_time='', xrsb_irrad='1.2e-4', flare_class='X1.2', active_region='3664'),
                dict(time='2024-05-10 04:00:00', xrsb_irrad='1e-6', flare_class='C1.0', active_region=''),
                dict(time='2024-05-11 00:00:00', xrsb_irrad='1e-4', flare_class='X1.0', active_region='3664')]
        result = archive.parse_flares(rows, self.day, self.day, region='13664', min_class='M')
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['region'], 13664)
        self.assertEqual(result[0]['start'], '2024-05-09T23:58:00Z')
        self.assertIsNone(result[0]['end'])
        self.assertEqual(archive.region_id('9393', date(2001, 4, 2)), 9393)
        self.assertEqual(archive.region_id('3664', self.day), 13664)

    def test_xray_legacy_and_modern_quality_flags(self):
        for suffix in ('flag', 'flags'):
            with self.subTest(suffix=suffix), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / 'xray.nc'
                with Dataset(path, 'w') as ds:
                    ds.createDimension('time', 4)
                    clock = ds.createVariable('time', 'f8', ('time',))
                    clock.units = 'seconds since 2024-05-10 00:00:00 UTC'
                    clock[:] = [0, 60, 120, 86400]
                    for band in ('xrsa', 'xrsb'):
                        flux = ds.createVariable(band + '_flux', 'f4', ('time',), fill_value=-9999)
                        flux[:] = [1e-5, 2e-5, -9999, 1e-4]
                        flags = ds.createVariable(band + '_' + suffix, 'u1', ('time',))
                        flags[:] = [0, 4, 0, 0]
                records = archive.parse_xray(path.read_bytes(), self.day)
                self.assertEqual(len(records), 3)
                self.assertAlmostEqual(records[0]['long'], 1e-5, places=10)
                self.assertIsNone(records[1]['long'])
                self.assertIsNone(records[2]['short'])

    def test_missing_xray_does_not_fall_back_to_live_data(self):
        with patch.object(archive, 'fetch') as fetch:
            response = self.client.get('/api/archive/xray?date=1989-03-13')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json['status'], 'unavailable')
        self.assertEqual(response.json['data'], [])
        fetch.assert_not_called()

    def test_source_error_is_explicit_and_other_sources_remain_independent(self):
        with patch.object(archive, 'fetch_json', side_effect=archive.requests.Timeout):
            response = self.client.get('/api/archive/kp?date=2024-05-10')
        self.assertEqual(response.json['status'], 'error')
        self.assertIn('message', response.json)

    def test_region_report_ignores_plages_and_returning_regions(self):
        text = 'I.  Regions with Sunspots.\n3664 S19W34 348 1090 Fkc 20 81 Beta-Gamma-Delta\nIA. H-alpha\n3661 S20W30 123\n'
        result = archive.parse_regions(text, self.day)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['region'], 13664)
        self.assertEqual(result[0]['spots'], 81)
        self.assertEqual(result[0]['magnetic'], 'Beta-Gamma-Delta')

    def test_search_validation_and_partial_years(self):
        for params in ({'start':'2024-05-10','end':'2024-05-01'},
                       {'start':'2020-01-01','end':'2024-01-01'},
                       {'start':'2024-05-01','end':'2024-05-10','region':'../bad'},
                       {'start':'2024-05-01','end':'2024-05-10','class':'G5'}):
            self.assertEqual(self.client.get('/api/archive-search', query_string=params).status_code, 400)
        with patch.object(archive, 'flare_rows', side_effect=archive.Unavailable):
            response = self.client.get('/api/archive-search?start=2023-12-31&end=2024-01-01')
        self.assertEqual(response.json['status'], 'partial')
        self.assertEqual(response.json['missing_years'], [2023, 2024])

    def test_legacy_xray_range_keeps_shape_and_reports_missing_dates(self):
        data = {'data': [{'time': '2024-05-10T00:00:00Z', 'short': None, 'long': 1e-5}],
                'satellite': 'GOES-16', 'file_url': 'https://example.org/science.nc'}
        def load(day):
            if day == self.day:
                return data
            raise archive.Unavailable()
        with patch.object(archive, 'load_xray', side_effect=load):
            response = self.client.get('/api/historical/goes-xray?start=2024-05-10&end=2024-05-11')
        self.assertEqual(response.json['status'], 'partial')
        self.assertEqual(response.json['missing_dates'], ['2024-05-11'])
        self.assertEqual(response.json['data'][0]['xrs_long'], 1e-5)
        self.assertIsNone(response.json['data'][0]['xrs_short'])
        self.assertEqual(self.client.get('/api/historical/goes-xray?start=2024-05-01&end=2024-05-12').status_code, 400)


if __name__ == '__main__':
    unittest.main()
