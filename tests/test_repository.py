"""The deployment files and docs match the code: health check, settings, pinned versions."""

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
SECRETS = {"ANTHROPIC_API_KEY", "BEERGAME_ACCESS_CODE"}


def env_names_in_code() -> set[str]:
    """Every BEERGAME_* variable the server mentions, plus the API key."""
    names = {"ANTHROPIC_API_KEY"}
    for path in [ROOT / "server.py", *(ROOT / "beergame").glob("*.py")]:
        names.update(re.findall(r"\bBEERGAME_[A-Z_]*[A-Z]\b", path.read_text(encoding="utf-8")))
    return names


def blueprint_service() -> dict:
    blueprint = yaml.safe_load((ROOT / "render.yaml").read_text(encoding="utf-8"))
    (service,) = blueprint["services"]
    return service


def test_health_check_answers_without_credentials(start_app):
    client = start_app(BEERGAME_ACCESS_CODE="classroom-code")

    response = client.get(blueprint_service()["healthCheckPath"])

    assert response.status_code == 200
    assert response.json() == {"ok": True}


def test_every_environment_variable_is_documented():
    names = env_names_in_code()
    assert len(names) > 10
    for doc in [".env.example", "README.md"]:
        text = (ROOT / doc).read_text(encoding="utf-8")
        assert [name for name in sorted(names) if name not in text] == [], doc


def test_render_blueprint_starts_the_server_and_keeps_secrets_out():
    service = blueprint_service()
    assert service["startCommand"] == "python server.py"
    env = {var["key"]: var for var in service["envVars"]}
    assert env["PYTHON_VERSION"]["value"].startswith("3.12.")
    for name in SECRETS:
        assert env[name].get("sync") is False and "value" not in env[name], name
    unknown = set(env) - env_names_in_code() - {"PYTHON_VERSION"}
    assert unknown == set(), "render.yaml sets variables the server does not read"


def test_requirements_are_pinned_to_exact_versions():
    pinned = re.compile(r"^[A-Za-z0-9._-]+(\[[a-z,]+\])?==[0-9][0-9A-Za-z.]*(\s*;.+)?$")
    for name in ["requirements.txt", "requirements-dev.txt"]:
        lines = [line.strip() for line in (ROOT / name).read_text(encoding="utf-8").splitlines()]
        requirements = [line for line in lines if line and not line.startswith(("#", "-r "))]
        assert requirements, name
        assert [line for line in requirements if not pinned.match(line)] == [], name
