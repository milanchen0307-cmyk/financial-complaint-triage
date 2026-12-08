"""Shared file-binding and local Git helpers for the independent-test replay."""
from pathlib import Path
import subprocess
from triage.locked_data import sha256


def validate_bindings(root,manifest):
    root=Path(root).resolve()
    for relative,expected in manifest['files'].items():
        path=(root/relative).resolve()
        if not path.is_relative_to(root): raise ValueError('Freeze path escapes project')
        if not path.is_file() or sha256(path)!=expected: raise ValueError('Frozen file changed: '+relative)


def _git(root,*args):
    return subprocess.check_output(['git','-c','safe.directory='+Path(root).resolve().as_posix(),*args],cwd=root,stderr=subprocess.PIPE)
