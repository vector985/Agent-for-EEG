import importlib.util
import json
import tempfile
import time
import unittest
from io import BytesIO
from pathlib import Path
from typing import ClassVar
from unittest.mock import patch

from benchmarks.run import Replay
from eeg_agent.cli import make_config
from eeg_agent.engine import Run
from eeg_agent.fixtures import make_bdf
from eeg_agent.workflow import reference

if importlib.util.find_spec("flask"):
    from eeg_agent.web import Options, create_app


@unittest.skipUnless(importlib.util.find_spec("flask"), "Install agent4eeg[web]")
class Workbench(unittest.TestCase):
    origin: ClassVar[dict[str, str]] = {"Origin": "http://localhost"}

    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.workspace = workspace.name
        self.client = create_app(self.workspace).test_client()

    def test_custom_model_uses_browser_transport_and_a_scoped_connection_origin(self):
        worker_url = "/assets/provider-worker.js"
        with self.client.get(
            worker_url, query_string={"model-origin": "http://127.0.0.1:11434"}
        ) as page:
            policy = page.headers["Content-Security-Policy"]
            self.assertIn("http://127.0.0.1:11434", policy.split("; ")[1].split())
        with self.client.get(
            worker_url,
            query_string={"model-origin": "https://bad.invalid; script-src *"},
        ) as page:
            self.assertNotIn("bad.invalid", page.headers["Content-Security-Policy"])
        with self.client.get(
            "/", query_string={"model-origin": "https://models.example"}
        ) as page:
            self.assertNotIn("models.example", page.headers["Content-Security-Policy"])

        url = self.begin(
            "agent",
            provider="custom",
            model="local-model",
            instruction="计算 8–13 Hz 绝对功率和柱状图。",
        )
        replay = Replay(reference())

        def relay(payload):
            self.assertEqual(payload["model"], "local-model")
            self.assertNotIn("thinking", payload)
            self.assertNotIn("temperature", payload)
            self.assertIn("tools", payload)
            return replay(payload)

        with patch(
            "eeg_agent.model.Chat._post",
            side_effect=AssertionError("backend network call"),
        ):
            self.assertEqual(self.wait_for_run(url, relay)["provider"], "custom")

    def begin(self, mode, **options):
        response = self.client.post(
            "/api/runs",
            headers=self.origin,
            data={"options": json.dumps({"mode": mode, "demo": True, **options})},
        )
        self.assertEqual(response.status_code, 202, response.get_json())
        return "/api/runs/" + response.get_json()["id"]

    def wait_for_run(self, url, relay=None):
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            run = self.client.get(url).get_json()
            if relay and run.get("request"):
                call = run["request"]
                response = self.client.post(
                    f"{url}/model/{call['id']}",
                    headers=self.origin,
                    json={"completion": relay(call["payload"])},
                )
                self.assertEqual(response.status_code, 204)
            elif run["state"] not in {"pending", "running"}:
                self.assertEqual(run["state"], "success", run.get("error"))
                return run
            time.sleep(0.05)
        self.fail("Web run did not finish")

    def test_visualization_uses_scientific_artifacts_for_spectrum_and_erp(self):
        with self.client.get("/") as page:
            self.assertEqual(page.status_code, 200)
            self.assertEqual(page.mimetype, "text/html")
            self.assertIn(b"/assets/app.js", page.data)
        source = make_bdf(Path(self.workspace) / "fixture.bdf")
        upload = self.client.post(
            "/api/runs",
            headers=self.origin,
            data={
                "options": json.dumps({"mode": "spectrum", "channels": ["Cz"]}),
                "recording": (
                    BytesIO(source.read_bytes()),
                    "recording.bdf",
                    "application/octet-stream",
                ),
            },
        )
        self.assertEqual(upload.status_code, 202, upload.get_json())
        spectrum = "/api/runs/" + upload.get_json()["id"]
        run = self.wait_for_run(spectrum)
        self.assertEqual(run["recording"], "recording.bdf")
        result = self.client.get(f"{spectrum}/visualization").get_json()
        self.assertEqual(result["line"]["labels"], ["Cz"])
        self.assertEqual(len(result["power"]), 1)
        self.assertAlmostEqual(result["power"][0]["power"], 449.9444, places=3)
        power = next(
            file for file in result["files"] if file["name"] == "bandpower.csv"
        )
        with self.client.get(
            f"{spectrum}/files/{power['artifact']}/{power['name']}"
        ) as response:
            self.assertEqual(response.status_code, 200)
            self.assertIn(b"Cz", response.data)

        erp = self.begin("erp", channel="Cz")
        self.wait_for_run(erp)
        chart = self.client.get(f"{erp}/visualization").get_json()["line"]
        self.assertEqual(chart["kind"], "erp")
        self.assertEqual(chart["channel"], "Cz")
        self.assertEqual(chart["trial_counts"], [1])

    def test_agent_dispatches_completions_to_browser_and_rejects_credentials(self):
        data = {
            "options": json.dumps(
                {"mode": "agent", "demo": True, "api_key": "test-secret"}
            )
        }
        response = self.client.post("/api/runs", headers=self.origin, data=data)
        self.assertEqual(response.status_code, 400)
        self.assertEqual(list(Path(self.workspace).iterdir()), [])
        origin = {"Origin": "https://example.com"}
        self.assertEqual(
            self.client.post("/api/runs", headers=origin, data=data).status_code, 403
        )

        with patch(
            "eeg_agent.model.Chat._post",
            side_effect=AssertionError("backend network call"),
        ):
            url = self.begin("agent", instruction="计算 8–13 Hz 绝对功率和柱状图。")
            run = self.wait_for_run(url, Replay(reference()))
        self.assertTrue(any(step["event"] == "model_request" for step in run["events"]))
        with self.client.get(url + "/report") as report:
            self.assertEqual(report.status_code, 200)
            self.assertIn(b"bandpower.csv", report.data)
            self.assertNotIn(b"test-secret", report.data)

    def test_interrupted_workflow_can_resume_once(self):
        run_id = "b10198b3-c7f5-4a92-8e77-21836e4cc7c0"
        folder = Path(self.workspace) / run_id
        source = make_bdf(Path(self.workspace) / "fixture.bdf")
        run = Run(
            folder,
            make_config(source, recording_name=source.name, web_mode="spectrum",
                        web_demo=True, **Options().configuration()),
        )
        run.set("status", "running")
        run.event("attempt", tool="import_recording")

        url = f"/api/runs/{run_id}"
        self.assertEqual(self.client.get(url).get_json()["state"], "interrupted")
        self.assertEqual(self.client.post(url + "/resume").status_code, 403)
        self.assertEqual(self.client.post(url + "/resume", headers=self.origin).status_code, 202)
        self.assertEqual(self.client.post(url + "/resume", headers=self.origin).status_code, 409)
        self.assertIn("resume", [event["event"] for event in self.wait_for_run(url)["events"]])
