"""Integration checks for the upgraded research workflow.

The suite uses an isolated SQLite file and the bundled synthetic EDF. It never
writes the production database or model artifacts.
"""
from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
APPROVED_TEMP = Path(os.environ.get(
    "NEURODETECT_TEST_TEMP",
    Path.home() / "AppData" / "Local" / "Temp" / "opencode",
))
APPROVED_TEMP.mkdir(parents=True, exist_ok=True)
TEST_DB = APPROVED_TEMP / "neurodetect_integration_test.db"
MISSING_EDF = APPROVED_TEMP / "neurodetect_missing_channel.edf"


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class UpgradeIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.chdir(ROOT)
        if TEST_DB.exists():
            TEST_DB.unlink()
        from config import Config
        Config.DB_PATH = str(TEST_DB)
        Config.SECRET_KEY = "integration-test-secret-only"

        cls.protected = {
            str(path): digest(path)
            for path in (
                ROOT / "models" / "alzheimer_centroid.joblib",
                ROOT / "models" / "scaler.joblib",
                ROOT / "models" / "model_metrics.json",
                ROOT / "neurodetect.db",
            )
        }
        import app as app_module
        app_module.app.config.update(TESTING=True, SECRET_KEY=Config.SECRET_KEY)
        cls.module = app_module
        cls.client = app_module.app.test_client()

        register = cls.client.post("/register", data={
            "full_name": "Integration Doctor",
            "email": "integration@example.test",
            "password": "TestPass123",
            "confirm_password": "TestPass123",
            "hospital": "Research Test Lab",
            "phone": "",
        })
        assert register.status_code == 302
        login = cls.client.post("/login", data={
            "email": "integration@example.test", "password": "TestPass123",
        })
        assert login.status_code == 302
        patient = cls.client.post("/patients/new", data={
            "full_name": "Synthetic Subject", "age": "70", "gender": "Other",
            "contact": "", "notes": "Automated test only",
        })
        assert patient.status_code == 302
        cls.patient_id = int(patient.headers["Location"].rstrip("/").split("/")[-1])

    @classmethod
    def tearDownClass(cls):
        # Logout invokes the application's own exact-file cleanup for the test
        # analysis. Then remove only known test files outside the project.
        cls.client.post("/logout")
        for path in (TEST_DB, MISSING_EDF):
            if path.exists():
                path.unlink()
        for path, before in cls.protected.items():
            assert digest(path) == before, f"protected artifact changed: {path}"

    def test_01_missing_channel_is_reported_and_rejected(self):
        from models.make_sample import synth_eeg, write_edf
        data, sfreq, channels = synth_eeg(duration=12)
        write_edf(str(MISSING_EDF), data[:-1], sfreq, channels[:-1])
        with open(MISSING_EDF, "rb") as handle:
            response = self.client.post("/upload-eeg", data={
                "patient_id": str(self.patient_id),
                "eeg_file": (io.BytesIO(handle.read()), "missing.edf"),
            }, content_type="multipart/form-data")
        self.assertEqual(response.status_code, 400)
        payload = response.get_json()
        self.assertFalse(payload["ok"])
        self.assertIn("P4", payload["quality"]["missing_channels"])
        self.assertFalse(payload["quality"]["analysis_allowed"])

    def test_02_complete_authenticated_workflow(self):
        from neuro.constants import ALZ_FEATURE_ORDER

        workspace = self.client.get(f"/patients/{self.patient_id}/analysis")
        self.assertEqual(workspace.status_code, 200)
        self.assertNotIn(b"Load Synthetic Demo EEG", workspace.data)
        self.assertNotIn(b"Download Demo EDF", workspace.data)
        self.assertEqual(self.client.get("/sample-eeg").status_code, 404)
        self.assertEqual(
            self.client.post(f"/patients/{self.patient_id}/sample-analysis").status_code,
            404,
        )

        sample_path = ROOT / "data" / "sample" / "sample_eeg.edf"
        with open(sample_path, "rb") as handle:
            loaded = self.client.post("/upload-eeg", data={
                "patient_id": str(self.patient_id),
                "eeg_file": (io.BytesIO(handle.read()), "integration_recording.edf"),
            }, content_type="multipart/form-data")
        self.assertEqual(loaded.status_code, 200)
        upload = loaded.get_json()
        self.assertTrue(upload["ok"])
        self.assertEqual(upload["quality"]["valid_channels"], 11)
        self.assertTrue(upload["quality"]["analysis_allowed"])
        self.assertEqual(upload["signal_preview"]["channels"],
                         ["O1", "O2", "Fz", "F3", "F4", "C3", "C4", "T5", "T6", "P3", "P4"])
        analysis_id = upload["analysis_id"]

        extracted = self.client.post("/extract-features", json={"analysis_id": analysis_id})
        self.assertEqual(extracted.status_code, 200)
        extraction = extracted.get_json()
        self.assertEqual(len(ALZ_FEATURE_ORDER), 32)
        self.assertTrue(extraction["advanced"])
        self.assertEqual(extraction["advanced"]["band_order"],
                         ["delta", "theta", "alpha", "beta", "gamma"])
        self.assertEqual(len(extraction["advanced"]["electrodes"]), 11)
        self.assertTrue(all(extraction["advanced"]["charts"]["topomaps"].values()))

        alzheimer = self.client.post("/analyze/alzheimer", json={"analysis_id": analysis_id})
        self.assertEqual(alzheimer.status_code, 200)
        alz = alzheimer.get_json()["result"]
        self.assertEqual(alz["feature_order"], list(ALZ_FEATURE_ORDER))
        self.assertEqual(alz["model_info"]["input_feature_order"], list(ALZ_FEATURE_ORDER))
        self.assertEqual(alz["model_info"]["input_feature_count"], 32)
        self.assertTrue(alz["xai"]["available"])
        self.assertEqual(alz["xai"]["selected_feature_count"], 16)
        self.assertLess(alz["xai"]["additivity_max_abs_error"], 1e-6)

        depression = self.client.post("/analyze/depression", json={"analysis_id": analysis_id})
        self.assertEqual(depression.status_code, 200)
        dep = depression.get_json()["result"]
        self.assertIn(dep["risk_level"], {"Low", "Moderate", "Elevated"})
        self.assertIn("threshold", dep["method"].lower())

        csv_response = self.client.get(f"/analysis/{analysis_id}/features.csv")
        self.assertEqual(csv_response.status_code, 200)
        header = csv_response.get_data(as_text=True).splitlines()[0].split(",")
        self.assertEqual(header, ["epoch", *ALZ_FEATURE_ORDER, "alpha_asymmetry"])

        result_page = self.client.get(f"/results/{analysis_id}")
        report_page = self.client.get(f"/report/{analysis_id}")
        metrics_page = self.client.get("/metrics")
        self.assertEqual(result_page.status_code, 200)
        self.assertEqual(report_page.status_code, 200)
        self.assertEqual(metrics_page.status_code, 200)
        self.assertIn(b"Advanced Brain-wave Analysis", result_page.data)
        self.assertIn(b"Explainable AI", result_page.data)
        self.assertIn(b"EEG Signal Quality Assessment", report_page.data)
        self.assertIn(b"html2pdf", report_page.data)
        self.assertIn(b"Dataset &amp; Split Transparency", metrics_page.data)
        self.assertNotIn(b"Model Evaluation &amp; Transparency", report_page.data)
        self.assertNotIn(b"Disclaimer", report_page.data)
        self.assertNotIn(b"Limitations", report_page.data)


if __name__ == "__main__":
    unittest.main(verbosity=2)
