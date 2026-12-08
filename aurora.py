"""Serve the WTUS SpaceWx decommissioning notice."""
import os

from flask import Flask, Response, render_template, send_file


# Retired static assets and data blueprints are no longer exposed.
app = Flask(__name__, static_folder=None)


@app.get("/", strict_slashes=False)
@app.get("/solar", strict_slashes=False)
@app.get("/historical", strict_slashes=False)
def index():
    response = app.make_response(render_template("index.html"))
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/decommissioned.png")
def decommissioned_graphic():
    return send_file(os.path.join(app.root_path, "IMG_E6238.png"), mimetype="image/png")


@app.route("/api", defaults={"path": ""})
@app.route("/api/<path:path>")
def retired_api(path):
    return Response(status=410, headers={"Cache-Control": "no-store"})


if __name__ == "__main__":
    app.run(
        debug=os.environ.get("FLASK_ENV") == "development",
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", 3005)),
        threaded=True,
    )
