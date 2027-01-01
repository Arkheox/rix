"""Model files: config.json is read when present, and never blocks or slows down a run.

huggingface_hub is replaced by a small fake (same cache rules for a pinned commit), so these tests need no network.
"""
import ast
import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from rix import assets  # noqa: E402

CONFIG_FILE = os.path.join(ROOT, "huggingface", "config.json")
NOT_IN_REPO = object()


class FakeHub(types.ModuleType):
    """A repository (set of names) and a local cache. Every request that reaches the network is recorded."""

    def __init__(self, folder, names):
        super().__init__("huggingface_hub")
        self.folder, self.names, self.online, self.requests, self.absent = folder, set(names), True, [], set()

    def _path(self, name):
        return os.path.join(self.folder, name)

    def try_to_load_from_cache(self, repo_id, filename, revision=None):
        if filename in self.absent:
            return NOT_IN_REPO
        return self._path(filename) if os.path.exists(self._path(filename)) else None

    def hf_hub_download(self, repo_id, filename, revision=None):
        if os.path.exists(self._path(filename)):        # pinned commit already in the cache: no request
            return self._path(filename)
        self.requests.append(filename)
        if not self.online:
            raise ConnectionError("no network")
        if filename not in self.names:
            self.absent.add(filename)
            raise FileNotFoundError(f"404 {filename}")
        os.makedirs(os.path.dirname(self._path(filename)), exist_ok=True)
        with open(self._path(filename), "w", encoding="utf-8") as fh:
            fh.write('{"model_version": "2.3"}' if filename == "config.json" else "x")
        return self._path(filename)


class TestConfigDownload(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.hub = FakeHub(tmp.name, list(assets.FILES.values()) + ["config.json"])
        for patch in (mock.patch.dict(sys.modules, {"huggingface_hub": self.hub}),
                      mock.patch.dict(os.environ)):
            patch.start()
            self.addCleanup(patch.stop)
        os.environ.pop("RIX_ASSETS", None)

    def test_config_is_fetched_once_with_the_model(self):
        out = assets.fetch_assets()
        self.assertEqual(set(out), set(assets.FILES) | {"config"})
        self.assertEqual(self.hub.requests.count("config.json"), 1)
        self.assertEqual(self.hub.requests[-1], "config.json")      # after the model files: a failed install is not counted
        self.assertEqual(assets.load_config(out)["model_version"], "2.3")
        self.hub.requests.clear()
        self.hub.online = False
        self.assertEqual(assets.fetch_assets(), out)
        self.assertEqual(self.hub.requests, [])                     # later runs make no request at all

    def test_repository_without_config(self):
        self.hub.names.discard("config.json")
        out = assets.fetch_assets()
        self.assertEqual(set(out), set(assets.FILES))
        self.assertEqual(assets.load_config(out), {})
        self.hub.requests.clear()
        self.assertEqual(assets.fetch_assets(), out)
        self.assertEqual(self.hub.requests, [])

    def test_model_installed_before_config_existed_works_offline(self):
        for name in assets.FILES.values():
            self.hub.hf_hub_download("repo", name)
        self.hub.requests.clear()
        self.hub.online = False
        self.assertEqual(set(assets.fetch_assets()), set(assets.FILES))
        self.assertEqual(self.hub.requests, [])

    def test_missing_model_file_is_still_an_error(self):
        self.hub.names.discard("naming_model.pkl")
        with self.assertRaises(FileNotFoundError):
            assets.fetch_assets()
        self.assertNotIn("config.json", self.hub.requests)


class TestConfigInLocalFolder(unittest.TestCase):
    def test_folder_with_and_without_config(self):
        with tempfile.TemporaryDirectory() as d:
            for name in assets.FILES.values():
                open(os.path.join(d, os.path.basename(name)), "w").close()
            out = assets.fetch_assets(d)
            self.assertEqual(set(out), set(assets.FILES))
            self.assertEqual(assets.load_config(out), {})
            path = os.path.join(d, "config.json")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("{broken")
            self.assertEqual(assets.load_config(assets.fetch_assets(d)), {})
            with open(path, "w", encoding="utf-8") as fh:
                fh.write('{"model_version": "2.3"}')
            self.assertEqual(assets.load_config(assets.fetch_assets(d)), {"model_version": "2.3"})


class TestConfigMatchesTheCode(unittest.TestCase):
    """huggingface/config.json is the copy to upload: it must describe the model this code downloads."""

    def setUp(self):
        with open(CONFIG_FILE, encoding="utf-8") as fh:
            self.config = json.load(fh)

    def test_files_and_training_run(self):
        self.assertEqual(self.config["files"], assets.FILES)
        self.assertEqual(assets.FILES["weights"].split("/")[0], self.config["training_run"])

    def test_network_is_the_one_that_was_trained(self):
        with open(os.path.join(ROOT, "docs", "results_v23d", "metrics.json"), encoding="utf-8") as fh:
            trained = json.load(fh)
        self.assertEqual(self.config["network"], trained["cfg"])
        self.assertEqual(self.config["training_run"], trained["hf_subdir"])

    def test_channels(self):
        with open(os.path.join(ROOT, "rix", "separator_v2.py"), encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        classes = next(ast.literal_eval(n.value) for n in tree.body
                       if isinstance(n, ast.Assign) and n.targets[0].id == "CLASSES")
        self.assertEqual(self.config["ink_classes"], classes)
        # RGB + Lab + colour plate + inks -> one affinity per offset + the fault map
        self.assertEqual(self.config["in_channels"], 3 + 3 + 3 + len(classes))
        self.assertEqual(self.config["out_channels"], len(self.config["network"]["offsets"]) + 1)


if __name__ == "__main__":
    unittest.main()
