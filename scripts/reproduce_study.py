"""Reproduce a historical study in a fresh, ignored, isolated workspace."""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from triage.locked_data import sha256
from triage.reproduction_data import require_workspace
from triage.experiment import save_json


def workspace_path(root,name):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*',name):raise ValueError('Use a simple workspace name')
    return Path(root).resolve()/'data/reproductions'/name


def install_tapt(root,bundle):
    root=Path(root);bundle=Path(bundle)
    manifest=json.loads((root/'artifacts/tapt_bundle.json').read_text())
    if sha256(bundle)!=manifest['sha256']:raise ValueError('TAPT bundle checksum mismatch')
    files=manifest['files']
    with tempfile.TemporaryDirectory(dir=root,prefix='tapt-assets-') as directory:
        stage=Path(directory)
        with zipfile.ZipFile(bundle) as z:
            if len(z.namelist())!=len(files) or set(z.namelist())!=set(files):raise ValueError('Unexpected TAPT bundle members')
            for name,expected in files.items():
                target=(root/name).resolve()
                if not name.startswith('models/') or not target.is_relative_to(root.resolve()):raise ValueError('Unsafe asset path')
                staged=stage/name;staged.parent.mkdir(parents=True,exist_ok=True)
                with z.open(name) as src,staged.open('wb') as out:shutil.copyfileobj(src,out)
                if sha256(staged)!=expected:raise ValueError('TAPT checkpoint checksum mismatch')
                if target.exists() and sha256(target)!=expected:raise FileExistsError('Refusing to replace weights')
            for name in files:
                target=root/name
                if not target.exists():
                    target.parent.mkdir(parents=True,exist_ok=True);(stage/name).replace(target)


def git(root,*args):
    return subprocess.run(['git','-c','safe.directory='+root.resolve().as_posix(),*args],cwd=root,check=True,capture_output=True,text=True)


def commit(root,message,*paths):
    git(root,'add','-f','--',*paths)
    git(root,'-c','user.name=Research reproduction','-c','user.email=reproduction@example.invalid','commit','-m',message)


def initialize(source,name,study,model_bundle,tapt_bundle):
    source=Path(source);work=workspace_path(source,name)
    work.mkdir(parents=True,exist_ok=False)
    if study not in {'tapt','april'}:raise ValueError('Unknown study')
    for folder in ['triage','scripts','docs','artifacts']:
        for path in (source/folder).rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts:
                dest=work/path.relative_to(source);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,dest)
    for name in ['pyproject.toml','uv.lock','.gitignore','.gitattributes']:
        shutil.copyfile(source/name,work/name)
    save_json(work/'reproduction.json',dict(study=study,purpose='historical reproduction only'))
    attributes=work/'reports/followup_evaluation/.gitattributes'
    attributes.parent.mkdir(parents=True,exist_ok=True)
    attributes.write_text('* -text\n',encoding='ascii')
    shutil.copyfile(source/'reports/pretrained_model.json',work/'reports/pretrained_model.json')
    candidate=source/'results/tapt/full/candidate_record.json'
    dest=work/'reports/selective_tapt/full/candidate_record.json'
    if study=='april':
        if model_bundle is None or tapt_bundle is None:raise ValueError('April reproduction requires both published model bundles')
        dest.parent.mkdir(parents=True);shutil.copyfile(candidate,dest)
        from scripts.install_assets import install
        install(work,model_bundle);install_tapt(work,tapt_bundle)
    git(work,'init')
    commit(work,'Initialize isolated historical reproduction','triage','scripts','docs','artifacts','pyproject.toml','uv.lock','.gitignore','.gitattributes','reproduction.json','reports/pretrained_model.json')
    print('Created',work,flush=True)
    return work


def run_script(work,name,*args):
    subprocess.run([sys.executable,str(work/'scripts'/name),*args],cwd=work,check=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['init','prepare','train','evaluate'])
    parser.add_argument('--name',required=True)
    parser.add_argument('--study',choices=['tapt','april'])
    parser.add_argument('--model-bundle',type=Path)
    parser.add_argument('--tapt-bundle',type=Path)
    parser.add_argument('--archive-dir',type=Path)
    args=parser.parse_args()
    if args.action=='init':
        if args.study is None:parser.error('init requires --study')
        initialize(ROOT,args.name,args.study,args.model_bundle,args.tapt_bundle);return
    work=workspace_path(ROOT,args.name);study=require_workspace(work)['study']
    if args.action=='prepare':
        # Execute the workspace snapshot, so subsequent seals bind the code used.
        command=[sys.executable,str(work/'scripts/prepare_reproduction_data.py')]
        if args.archive_dir is not None:command+=['--archive-dir',str(args.archive_dir.resolve())]
        subprocess.run(command,cwd=work,check=True)
    elif args.action=='train':
        if study!='tapt':raise ValueError('Training is forbidden in the fixed April reproduction')
        run_script(work,'prepare_pretrained.py')
        run_script(work,'run_selective_tapt.py')
    else:
        if study!='april':raise ValueError('April evaluation requires its own fixed-model workspace')
        if (work/'reports/followup_evaluation/final_results.json').exists():raise FileExistsError('Evaluation already complete')
        freeze=work/'reports/followup_evaluation/freeze.json'
        if not freeze.exists():
            for stage in ['calibration','threshold_selection']:
                run_script(work,'run_followup_locked.py',stage)
            if not (work/'reports/followup_evaluation/policies.json').exists():run_script(work,'run_followup_locked.py','fit')
            run_script(work,'run_followup_locked.py','seal')
        relative=freeze.relative_to(work).as_posix()
        # A restart after sealing may still need to commit the unchanged seal.
        found=subprocess.run(['git','-c','safe.directory='+work.as_posix(),'show','HEAD:'+relative],cwd=work,capture_output=True)
        if found.returncode or json.loads(found.stdout)!=json.loads(freeze.read_text()):
            commit(work,'Seal historical replay before April inference',relative)
        for stage in ['final_test','evaluate','report']:run_script(work,'run_followup_locked.py',stage)
        print('Historical reproduction complete. This is not a new independent test.',flush=True)


if __name__=='__main__':main()
