import csv
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "src"


class DatasetCLITest(unittest.TestCase):
    def run_script(self, script, with_data=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(SOURCE, root / "src", ignore=shutil.ignore_patterns("__pycache__"))
            if with_data:
                data = root / "data"
                data.mkdir()
                with (data / "creditcard.csv").open("w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["Time", *[f"V{i}" for i in range(1, 29)], "Amount", "Class"])
                    for i in range(4):
                        writer.writerow([i, *([i] * 28), 10 + i, i % 2])
            return subprocess.run(
                [sys.executable, str(root / "src" / script)],
                cwd=root, capture_output=True, text=True, timeout=90,
            )

    def test_missing_dataset_exits_unsuccessfully(self):
        for script in ("check_data.py", "eda.py"):
            with self.subTest(script=script):
                result = self.run_script(script)
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertIn("creditcard.csv", result.stderr)
                self.assertIn("https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud", result.stderr)

    def test_dataset_summary_accepts_valid_fixture(self):
        result = self.run_script("check_data.py", with_data=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("4 rows x 31 columns", result.stdout)


if __name__ == "__main__":
    unittest.main()
