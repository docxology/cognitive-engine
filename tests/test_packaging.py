"""Offline packaging checks against a disposable copy of the build inputs."""

from email.parser import Parser
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tomllib
from zipfile import ZipFile

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


ROOT = Path(__file__).resolve().parents[1]


def _assert_metadata(raw):
    metadata = Parser().parsestr(raw.decode("utf-8"))
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert canonicalize_name(metadata["Name"]) == canonicalize_name(project["name"])
    assert metadata["Version"] == project["version"]
    assert metadata["Requires-Python"] == project["requires-python"]
    assert metadata["Description-Content-Type"] == "text/markdown"
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert metadata.get_payload().strip().splitlines() == readme.strip().splitlines()
    requirements = {
        Requirement(line)
        for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    assert requirements
    assert {Requirement(value) for value in metadata.get_all("Requires-Dist", [])} == requirements


def test_source_wheel_and_editable_metadata(tmp_path):
    """Build the wheel from the sdist and exercise the editable frontend without downloads."""
    source = tmp_path / "source"
    source.mkdir()
    for name in ("pyproject.toml", "setup.py", "MANIFEST.in", "requirements.txt", "README.md", "LICENSE"):
        shutil.copyfile(ROOT / name, source / name)
    for package in ("cognitive_engine", "setup"):
        for module in (ROOT / package).rglob("*.py"):
            target = source / module.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(module, target)

    # The default build sequence unpacks the sdist to build its wheel.
    dist = tmp_path / "dist"
    subprocess.run(
        [sys.executable, "-m", "build", "--no-isolation", "--outdir", str(dist)],
        cwd=source,
        check=True,
    )
    (archive,) = dist.glob("*.tar.gz")
    with tarfile.open(archive) as sdist:
        for filename in ("requirements.txt", "README.md"):
            (member,) = [
                name for name in sdist.getnames()
                if name.count("/") == 1 and name.endswith("/" + filename)
            ]
            with sdist.extractfile(member) as archived:
                assert archived.read().splitlines() == (ROOT / filename).read_bytes().splitlines()
    (wheel,) = dist.glob("*.whl")
    with ZipFile(wheel) as package:
        assert "cognitive_engine/engine.py" in package.namelist()
        assert "cognitive_engine/fractal/binding.py" in package.namelist()
        (metadata,) = [name for name in package.namelist() if name.endswith(".dist-info/METADATA")]
        _assert_metadata(package.read(metadata))

    target = tmp_path / "editable"
    subprocess.run(
        [
            sys.executable, "-m", "pip", "--disable-pip-version-check", "--no-cache-dir",
            "install", "--no-index", "--no-build-isolation", "--no-deps",
            "--target", str(target), "--editable", ".",
        ],
        cwd=source,
        check=True,
    )
    (info,) = target.glob("*.dist-info")
    _assert_metadata((info / "METADATA").read_bytes())
    direct_url = json.loads((info / "direct_url.json").read_text(encoding="utf-8"))
    assert direct_url["dir_info"]["editable"] is True
