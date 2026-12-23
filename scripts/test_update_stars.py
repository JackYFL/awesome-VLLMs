"""Offline regression tests for the daily star cache."""
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import check_catalog
import update_stars as stars


HOME = "jackyfl/awesome-vllms"
PAPER = "example/paper"


def repo(name, count):
    return {"full_name": name, "stargazers_count": count}


class RefreshTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "data").mkdir()
        for key, value in (("catalog", '[{"code":"https://github.com/Example/Paper.git"}]'),
                           ("additions", "[]"), ("daily", "[]")):
            (root / "data" / (key + ".js")).write_text(f"window.{key.upper()} = {value};")
        self.output = root / "data" / "stars.js"
        self.old = {"stars": 37, "date": "2025-01-01", "repo": "Example/Paper"}
        for mock in (patch.dict(os.environ, GITHUB_STEP_SUMMARY=""),
                     patch.object(check_catalog, "ROOT", root),
                     patch.object(stars, "OUTPUT", self.output),
                     patch("time.sleep"), patch("sys.stdout", new_callable=io.StringIO)):
            mock.start()
            self.addCleanup(mock.stop)
        stars.write_cache({PAPER: self.old})

    @patch.object(stars, "request")
    def test_partial_failure_preserves_old_value_and_date(self, request):
        request.side_effect = [{"items": [repo(HOME, 0), repo("other/repo", 99)]},
                               {"message": "Not Found"}]
        stars.main()
        cache = check_catalog.load("stars")
        self.assertEqual(set(cache), {PAPER, HOME})
        self.assertEqual(cache[PAPER], self.old)
        self.assertEqual(cache[HOME]["stars"], 0)
        self.assertEqual(cache[HOME]["date"], stars.TODAY)

    @patch.object(stars, "request")
    def test_total_failure_never_replaces_file(self, request):
        before = self.output.read_bytes()
        request.side_effect = RuntimeError("API rate limit exceeded")
        with self.assertRaises(SystemExit):
            stars.main()
        self.assertEqual(self.output.read_bytes(), before)

    @patch.object(stars, "request")
    def test_force_updates_today_and_resolves_renames(self, request):
        request.return_value = {"items": [repo(HOME, 10), repo(PAPER, 38)]}
        stars.main()
        request.reset_mock()
        stars.main()
        request.assert_not_called()
        request.side_effect = [{"items": [repo(HOME, 11)]}, repo("Example/NewName", 39)]
        stars.main(force=True)
        request.assert_called_with("/repos/example/paper")
        self.assertEqual(check_catalog.load("stars")[PAPER],
                         {"stars": 39, "date": stars.TODAY, "repo": "Example/NewName"})

    @patch.object(stars, "request")
    def test_invalid_counts_do_not_overwrite_cache(self, request):
        request.side_effect = [{"items": [repo(HOME, 5), repo(PAPER, True)]}, repo(PAPER, -1)]
        stars.main()
        self.assertEqual(check_catalog.load("stars")[PAPER], self.old)

    @patch.dict(os.environ, GH_TOKEN="test-only")
    @patch("subprocess.check_output", return_value=b"{}")
    def test_token_does_not_appear_in_curl_arguments(self, curl):
        stars.request("/repos/" + HOME)
        self.assertNotIn("test-only", " ".join(curl.call_args.args[0]))
        self.assertIn(b"Bearer test-only", curl.call_args.kwargs["input"])


if __name__ == "__main__":
    unittest.main()
