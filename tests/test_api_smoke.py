"""Smoke tests through the HTTP API: pages load and a human session can start."""

import re

from support import ROLES, create_session, get_state, join_players, start, submit_week, wait_for_state

# Loaded at runtime by the guide screen, so they do not appear as src/href in the page.
RUNTIME_PAGES = ["/static/guide-human.html", "/static/guide-ai.html"]


def test_index_page_and_its_static_assets_load(client):
    page = client.get("/")
    assert page.status_code == 200
    assert "<html" in page.text

    assets = re.findall(r'(?:src|href)="(/static/[^"?#]+)', page.text)
    assert assets, "the page should load its CSS and scripts from /static/"
    for url in assets + RUNTIME_PAGES:
        assert client.get(url).status_code == 200, url


def test_create_join_and_start_human_session(client):
    sid = create_session(client, rounds=1, play_mode="human")
    join_players(client, sid, 4)

    teams = start(client, sid)["teams"]

    assert len(teams) == 1
    role_map = teams[0]["role_map"]
    assert sorted(role_map) == sorted(ROLES)
    assert len(set(role_map.values())) == 4, "four players should get one role each"
    assert get_state(client, sid)["phase"] == "playing"

    # Finish the one-week game so no game loop is left waiting for orders.
    submit_week(client, sid, teams[0], 1, {(role, 1): 4 for role in ROLES})
    assert wait_for_state(client, sid, lambda s: s["phase"] == "finished")
