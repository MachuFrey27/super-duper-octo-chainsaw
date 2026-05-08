"""Flask dashboard for reviewing speeding infractions."""

import os

import yaml
from flask import Flask, abort, render_template, request, send_file

from storage.database import InfractionStore

app = Flask(__name__)

_store: InfractionStore | None = None
_cfg: dict = {}


def init_app(cfg: dict) -> None:
    global _store, _cfg
    _cfg = cfg
    _store = InfractionStore(cfg["paths"]["database"])


@app.route("/")
def index():
    tier = request.args.get("tier")
    infractions = _store.get_all(tier=tier or None, limit=300)
    counts = _store.tier_counts()
    return render_template(
        "index.html",
        infractions=infractions,
        counts=counts,
        active_tier=tier or "all",
        speed_limit=_cfg["speed"]["limit_mph"],
    )


@app.route("/infraction/<int:infraction_id>")
def detail(infraction_id: int):
    rec = _store.get_by_id(infraction_id)
    if rec is None:
        abort(404)
    return render_template("detail.html", rec=rec, speed_limit=_cfg["speed"]["limit_mph"])


@app.route("/media/<path:filepath>")
def serve_media(filepath: str):
    """Serve video clips and images from the data directory."""
    full_path = os.path.join(_cfg["paths"]["clips_dir"], "..", filepath)
    full_path = os.path.normpath(full_path)
    clips_base = os.path.normpath(_cfg["paths"]["clips_dir"])

    # Security: only serve files inside the clips directory
    if not full_path.startswith(clips_base):
        abort(403)
    if not os.path.isfile(full_path):
        abort(404)
    return send_file(full_path)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Speed camera dashboard")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    init_app(cfg)
    app.run(
        host=cfg["dashboard"]["host"],
        port=cfg["dashboard"]["port"],
        debug=cfg["dashboard"]["debug"],
    )


if __name__ == "__main__":
    main()
