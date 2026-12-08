import json
import os
import shutil
import subprocess
import time
import uuid
from urllib.error import URLError
from urllib.request import Request, urlopen

import pytest


def _request_json(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    body = None
    headers = {}
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    request = Request(url, data=body, headers=headers, method=method)
    with urlopen(request, timeout=5) as response:
        return response.status, json.loads(response.read())


def _published_port(container_name: str) -> int:
    output = subprocess.check_output(
        ["docker", "port", container_name, "8000/tcp"],
        text=True,
    ).strip()
    return int(output.rsplit(":", 1)[1])


@pytest.mark.e2e
def test_containerized_api_end_to_end() -> None:
    if shutil.which("docker") is None:
        pytest.skip("Docker is required for the containerized E2E test")

    image = os.getenv("E2E_IMAGE", "eg-bert-sentiment:e2e")
    container = f"eg-bert-e2e-{uuid.uuid4().hex[:10]}"
    if os.getenv("E2E_BUILD", "1") == "1":
        build_command = ["docker", "build", "-t", image]
        base_image = os.getenv("E2E_BASE_IMAGE")
        if base_image:
            build_command.extend(
                [
                    "--build-arg",
                    f"BASE_IMAGE={base_image}",
                    "--build-arg",
                    "SKIP_DEPENDENCY_INSTALL=1",
                ]
            )
        build_command.append(".")
        subprocess.run(build_command, check=True)
    subprocess.run(
        [
            "docker",
            "run",
            "-d",
            "--rm",
            "--name",
            container,
            "-p",
            "127.0.0.1::8000",
            image,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )

    try:
        port = _published_port(container)
        base_url = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            try:
                status_code, body = _request_json(f"{base_url}/health/ready")
                if status_code == 200 and body == {"status": "ready"}:
                    break
            except (OSError, URLError):
                pass
            time.sleep(2)
        else:
            raise AssertionError("container did not become ready within 120 seconds")

        assert _request_json(f"{base_url}/health/live") == (200, {"status": "ok"})

        status_code, prediction = _request_json(
            f"{base_url}/v1/predict",
            method="POST",
            payload={"text": "الخدمة ممتازة أوي وأنصح بيها"},
        )
        assert status_code == 200
        assert prediction["sentiment"] in {"negative", "neutral", "positive"}
        assert set(prediction["probabilities"]) == {
            "negative",
            "neutral",
            "positive",
        }

        status_code, batch = _request_json(
            f"{base_url}/v1/predict/batch",
            method="POST",
            payload={"texts": ["حلو", "مش بطال"]},
        )
        assert status_code == 200
        assert len(batch["predictions"]) == 2
    finally:
        subprocess.run(
            ["docker", "rm", "-f", container],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

