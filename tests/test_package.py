import ast
import subprocess
import sys
from pathlib import Path

import noaimus


def test_version_is_exposed() -> None:
    assert noaimus.__version__


def test_engine_imports_only_the_standard_library() -> None:
    # The engine stays independent: importing it must not pull in any third-party
    # package.
    code = (
        "import sys;"
        "before = set(sys.modules);"
        "import noaimus.engine;"
        "new = {m.split('.')[0] for m in set(sys.modules) - before};"
        "new -= set(sys.stdlib_module_names) | {'noaimus'};"
        "sys.exit(', '.join(sorted(new)) or 0)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_agents_cannot_reach_the_game_behind_their_observations() -> None:
    # Agents do not cheat: nothing in the agents package imports the engine's
    # game, the environment or the runner, where the other hands are.
    hidden = {"Game", "Environment"}
    for path in (Path(noaimus.__file__).parent / "agents").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
                names: set[str] = set()
            elif isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
                names = {alias.name for alias in node.names}
            else:
                continue
            assert not names & hidden, path.name
            for module in modules:
                assert not module.startswith("noaimus.runner"), path.name
                assert module not in ("noaimus.engine.game", "noaimus.env.environment")
