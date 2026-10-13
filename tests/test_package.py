import subprocess
import sys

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
