"""Private Space: compute fixed synthetic examples once per worker, before serving."""

import os
from secrets import compare_digest

from flask import Flask, Response, render_template_string, request

from utils import evidence, screener

PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Requirement review</title>
<style>body{max-width:46rem;margin:auto;padding:2rem;font:17px/1.55 system-ui;color:#192538}
section{border-top:2px solid #25736a}strong{color:#18594e}li{margin-bottom:1rem}</style>
<main><h1>Requirement review</h1>
<p>MPNet wording similarity on synthetic examples. Classification, batch screening
and uploads are unavailable. Evidence is a wording heuristic, not a hiring assessment.</p>
{% for cv, score, rows in samples %}
<section><h2>Example {{ loop.index }} · {{ score }} similarity</h2>
<p>{{ cv }}</p><ol>{% for row in rows %}
<li>{{ row.requirement }} <strong>{{ row.status }}</strong>
{% if row.evidence %}<br>“{{ row.evidence }}”{% endif %}</li>
{% endfor %}</ol></section>{% endfor %}</main></html>"""


def examples():
    score = screener.matching_only()
    job = "Use Git.\nUse Git for 3 years.\nUse Java."
    return [
        (cv, score(cv, job)["score"], evidence.analyze(cv, job))
        for cv in (
            "Used Git for 2 years.",
            "Used Java for 4 years.\nUsed Git for 5 years.",
        )
    ]


def create_app() -> Flask:
    password = os.getenv("DEMO_PASSWORD", "").encode()
    if len(password) < 32:
        raise RuntimeError("Set a random DEMO_PASSWORD of at least 32 bytes.")
    samples = examples()
    app = Flask(__name__, static_folder=None)

    @app.get("/")
    def home():
        auth = request.authorization
        if (
            not auth
            or auth.type != "basic"
            or auth.username != "viewer"
            or not compare_digest((auth.password or "").encode(), password)
        ):
            return Response(
                status=401, headers={"WWW-Authenticate": 'Basic realm="Demo"'}
            )
        return Response(
            render_template_string(PAGE, samples=samples),
            headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"},
        )

    return app
