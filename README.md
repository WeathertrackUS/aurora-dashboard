# WTUS SpaceWx

The site was decommissioned on December 8, 2026. It now displays only the
provided `IMG_E6238.png` graphic, scaled to fit the viewport without cropping.
There is no navigation, dashboard JavaScript, external content, or data refresh.

The `/`, `/solar`, and `/historical` pages all show the notice. Retired `/api`
endpoints return HTTP 410 Gone. The old data blueprint, generated-image routes,
static assets, and background map refresh are no longer served by the app.
Legacy archive files remain in the repository for reference.

## Run locally

```powershell
pip install -r requirements.txt
python aurora.py
```

Open <http://localhost:3005>. Set `HOST` and `PORT` to override the defaults.
The existing production entry point, `gunicorn aurora:app`, is unchanged.
