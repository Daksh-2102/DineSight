"""
DineSight AI - Master Runner & Multi-Phase Integration Tests (Milestone 12)
===========================================================================
Validates end-to-end integration across all runner scripts and operational modes:
1. Master Application Runner (run.py) in RAW, DETECT, TRACK, and FULL modes.
2. Command-line argument parsing and parameter overrides.
3. Phase-specific launcher scripts (run_phase1.py, run_phase2.py, run_phase3.py).
4. Headless execution stability and graceful resource deallocation.
"""

import os
import sys
import subprocess
import unittest

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


class TestMasterRunnerIntegration(unittest.TestCase):
    """End-to-end integration test suite for DineSight runners and CLI interfaces."""

    @classmethod
    def setUpClass(cls):
        cls.python_exe = sys.executable
        cls.video_path = (
            "1796713816471.mp4"
            if os.path.exists("1796713816471.mp4")
            else "data/sample_videos/restaurant_cctv_sample.mp4"
        )
        assert os.path.exists(cls.video_path), f"Video not found: {cls.video_path}"

    def _run_script(self, script_path: str, extra_args: list, use_temp_db: bool = True) -> subprocess.CompletedProcess:
        """Helper to invoke a Python script with timeout and output capture."""
        import tempfile
        env = dict(os.environ)
        tmp_db = None
        if use_temp_db:
            fd, tmp_db = tempfile.mkstemp(suffix=".db")
            os.close(fd)
            env["DATABASE_URL"] = f"sqlite:///{tmp_db}"
        cmd = [self.python_exe, script_path, "--source", self.video_path, "--headless", "--max-frames", "5"] + extra_args
        try:
            result = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=30,
                env=env,
            )
            return result
        finally:
            if tmp_db and os.path.exists(tmp_db):
                try:
                    os.remove(tmp_db)
                except Exception:
                    pass

    def test_01_master_runner_raw_mode(self):
        """Verify run.py executes cleanly in RAW mode."""
        res = self._run_script("run.py", ["--mode", "raw"])
        self.assertEqual(res.returncode, 0, f"run.py RAW failed with stderr:\n{res.stderr}")
        self.assertIn("Active Mode  : RAW", res.stdout)
        self.assertIn("Reached target max frames", res.stdout)

    def test_02_master_runner_detect_mode(self):
        """Verify run.py executes cleanly in DETECT mode."""
        res = self._run_script("run.py", ["--mode", "detect", "--conf", "0.25"])
        self.assertEqual(res.returncode, 0, f"run.py DETECT failed with stderr:\n{res.stderr}")
        self.assertIn("Active Mode  : DETECT", res.stdout)
        self.assertIn("Reached target max frames", res.stdout)

    def test_03_master_runner_track_mode(self):
        """Verify run.py executes cleanly in TRACK mode."""
        res = self._run_script("run.py", ["--mode", "track", "--conf", "0.20"])
        self.assertEqual(res.returncode, 0, f"run.py TRACK failed with stderr:\n{res.stderr}")
        self.assertIn("Active Mode  : TRACK", res.stdout)
        self.assertIn("Reached target max frames", res.stdout)

    def test_04_master_runner_full_mode(self):
        """Verify run.py executes cleanly in FULL mode with hybrid spatial association."""
        res = self._run_script(
            "run.py",
            ["--mode", "full", "--assoc-mode", "hybrid", "--tableware", "--session-id", "TEST_RUNNER_SESSION"],
            use_temp_db=True,
        )
        self.assertEqual(res.returncode, 0, f"run.py FULL failed with stderr:\n{res.stderr}")
        self.assertIn("Active Mode  : FULL", res.stdout)
        self.assertIn("Reached target max frames", res.stdout)

    def test_05_phase1_runner(self):
        """Verify run_phase1.py executes cleanly in headless mode."""
        res = self._run_script("run_phase1.py", [])
        self.assertEqual(res.returncode, 0, f"run_phase1.py failed with stderr:\n{res.stderr}")
        self.assertIn("VIDEO INGESTION ENGINE", res.stdout)
        self.assertIn("Reached target max frames", res.stdout)

    def test_06_phase2_runner(self):
        """Verify run_phase2.py executes cleanly in headless mode."""
        res = self._run_script("run_phase2.py", ["--conf", "0.25"])
        self.assertEqual(res.returncode, 0, f"run_phase2.py failed with stderr:\n{res.stderr}")
        self.assertIn("PHASE 2: DETECTION & TRACKING", res.stdout)
        self.assertIn("Reached target max frames", res.stdout)

    def test_07_phase3_runner(self):
        """Verify run_phase3.py executes cleanly in headless mode."""
        res = self._run_script("run_phase3.py", ["--dwell", "2.0"])
        self.assertEqual(res.returncode, 0, f"run_phase3.py failed with stderr:\n{res.stderr}")
        self.assertIn("PHASE 3: TABLE STATES & QUEUE MONITORING", res.stdout)
        self.assertIn("Reached target max frames", res.stdout)

    def test_08_master_runner_api_mode_registered(self):
        """Verify run.py registers --mode api, --host, and --port."""
        cmd = [self.python_exe, "run.py", "--help"]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=25)
        self.assertEqual(res.returncode, 0)
        self.assertIn("api", res.stdout)
        self.assertIn("--host", res.stdout)
        self.assertIn("--port", res.stdout)

    def test_09_master_runner_dashboard_mode_registered(self):
        """Verify run.py registers --mode dashboard, --frontend-port, and --with-backend."""
        cmd = [self.python_exe, "run.py", "--help"]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=25)
        self.assertEqual(res.returncode, 0)
        self.assertIn("dashboard", res.stdout)
        self.assertIn("--frontend-port", res.stdout)
        self.assertIn("--with-backend", res.stdout)

    def test_10_phase5_runner_registered(self):
        """Verify run_phase5.py executes --help cleanly."""
        cmd = [self.python_exe, "run_phase5.py", "--help"]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=25)
        self.assertEqual(res.returncode, 0)
        self.assertIn("DineSight AI - Phase 5", res.stdout)
        self.assertIn("--with-backend", res.stdout)
        self.assertIn("--build", res.stdout)

    def test_11_phase4_runner_registered(self):
        """Verify run_phase4.py executes --help and --check cleanly."""
        cmd = [self.python_exe, "run_phase4.py", "--help"]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=25)
        self.assertEqual(res.returncode, 0)
        self.assertIn("Phase 4", res.stdout)
        self.assertIn("--check", res.stdout)
        self.assertIn("--vision", res.stdout)

    def test_12_master_runner_fullstack_mode_registered(self):
        """Verify run.py registers --mode fullstack and --vision."""
        cmd = [self.python_exe, "run.py", "--help"]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=25)
        self.assertEqual(res.returncode, 0)
        self.assertIn("fullstack", res.stdout)
        self.assertIn("--vision", res.stdout)

    def test_13_phase_mode_aliases(self):
        """Verify run.py registers phase1 through phase5 aliases in --help."""
        cmd = [self.python_exe, "run.py", "--help"]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=25)
        self.assertEqual(res.returncode, 0)
        self.assertIn("phase1", res.stdout)
        self.assertIn("phase2", res.stdout)
        self.assertIn("phase3", res.stdout)
        self.assertIn("phase4", res.stdout)
        self.assertIn("phase5", res.stdout)


if __name__ == "__main__":
    unittest.main()
