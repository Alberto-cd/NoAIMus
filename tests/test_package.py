import subprocess
import sys

import noaimus


def test_version_is_exposed() -> None:
    assert noaimus.__version__


def test_engine_imports_only_the_standard_library() -> None:
    # The engine stays independent: importing it must not pull in any third-party
    # package.
    code = (
        "import sys, noaimus.engine;"
        "third_party = {m.split('.')[0] for m in sys.modules};"
        "third_party -= set(sys.stdlib_module_names);"
        "third_party -= {'noaimus'};"
        "third_party = {m for m in third_party if not m.startswith('_')};"
        "sys.exit(', '.join(sorted(third_party)) or 0)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
