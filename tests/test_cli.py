"""Dependency-free regression checks; model-backed tests remain separate."""
import ast
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import main


class CliTests(unittest.TestCase):
    def cli(self, *args):
        with tempfile.TemporaryDirectory() as workdir:
            result = subprocess.run(
                [sys.executable, '-B', str(ROOT / 'main.py'), *args],
                cwd=workdir, capture_output=True, text=True, timeout=10,
            )
            self.assertEqual(list(Path(workdir).iterdir()), [])
            return result

    def test_help_without_runtime_dependencies_or_side_effects(self):
        result = self.cli('--help')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--mode', result.stdout)

    def test_missing_file_rejected_before_pipeline_import(self):
        for args in (('--mode', 'file'), ('--mode', 'file', '--video', 'missing.mp4')):
            with self.subTest(args=args):
                result = self.cli(*args)
                self.assertEqual(result.returncode, 2)
                self.assertIn('video', result.stderr.lower())
                self.assertNotIn('Traceback', result.stderr)

    def test_invalid_arguments_rejected_without_importing_models(self):
        for args in (('--frames', '0'), ('--frames', '-1'), ('--threshold', 'nan'),
                     ('--threshold', '2.1'), ('--port', '65536')):
            with self.subTest(args=args):
                result = self.cli(*args)
                self.assertEqual(result.returncode, 2)
                self.assertNotIn('Traceback', result.stderr)

    def test_synthetic_dispatch_passes_explicit_arguments(self):
        pipeline = MagicMock()
        fake_module = types.ModuleType('pipeline.video_pipeline')
        fake_module.VideoPipeline = pipeline
        args = ['main.py', '--mode', 'test', '--frames', '7', '--threshold', '0.8',
                '--show-weights', '--no-llm']
        with patch.dict(sys.modules, {'pipeline.video_pipeline': fake_module}), patch.object(sys, 'argv', args):
            main.main()
        pipeline.assert_called_once_with(video_source='test', use_llm=False,
                                         threshold_override=0.8, show_weights=True)
        pipeline.return_value.run.assert_called_once_with(max_frames=7)

    def test_dashboard_imports_only_selected_variant(self):
        regular = types.ModuleType('ui.dashboard')
        pro = types.ModuleType('ui.dashboard_pro')
        regular.launch_dashboard = MagicMock()
        pro.launch_dashboard = MagicMock()
        with patch.dict(sys.modules, {'ui.dashboard': regular, 'ui.dashboard_pro': pro}):
            main.run_dashboard_mode(False, pro=False)
            regular.launch_dashboard.assert_called_once_with(use_llm=False)
            pro.launch_dashboard.assert_not_called()
            main.run_dashboard_mode(True, pro=True)
            pro.launch_dashboard.assert_called_once_with()
            self.assertEqual(regular.launch_dashboard.call_count, 1)

    def test_api_dispatch_does_not_enable_debug_by_default(self):
        api = types.ModuleType('api.app')
        api.run_server = MagicMock()
        with patch.dict(sys.modules, {'api.app': api}), patch.object(sys, 'argv', ['main.py', '--mode', 'api']):
            main.main()
        api.run_server.assert_called_once_with(port=5000, debug=False)

    def test_local_server_defaults(self):
        # Inspect startup declarations without importing runtime dependencies or binding ports.
        tree = ast.parse((ROOT / 'api/app.py').read_text())
        run_server = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'run_server')
        defaults = dict(zip([a.arg for a in run_server.args.args], run_server.args.defaults))
        self.assertEqual(ast.literal_eval(defaults['host']), '127.0.0.1')
        self.assertIs(ast.literal_eval(defaults['debug']), False)
        guard = next(n for n in tree.body if isinstance(n, ast.If) and ast.unparse(n.test) == "__name__ == '__main__'")
        self.assertEqual(ast.unparse(guard.body[0]), 'run_server()')
        for p in ('ui/dashboard.py', 'ui/dashboard_pro.py'):
            tree = ast.parse((ROOT / p).read_text())
            launch = next(n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'launch')
            keywords = {k.arg: k.value for k in launch.keywords}
            self.assertEqual(ast.literal_eval(keywords['server_name']), '127.0.0.1')
            self.assertIs(ast.literal_eval(keywords['share']), False)


if __name__ == '__main__':
    unittest.main()
