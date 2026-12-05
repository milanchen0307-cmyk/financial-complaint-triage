"""Download public base model at an explicit immutable revision; no credentials."""
import json
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
repo = 'distilbert/distilbert-base-uncased'
metadata_path = ROOT / 'reports/pretrained_model.json'
revision = (json.loads(metadata_path.read_text())['revision'] if metadata_path.exists()
            else HfApi().model_info(repo, token=False).sha)
path = snapshot_download(repo, revision=revision, token=False,
    local_dir=ROOT/'models/distilbert-base-uncased',
    allow_patterns=['config.json','tokenizer.json','tokenizer_config.json','vocab.txt','model.safetensors','special_tokens_map.json'])
metadata_path.write_text(json.dumps(dict(repo=repo, revision=revision, license='Apache-2.0',
    pretrained_only=True, source='https://huggingface.co/'+repo), indent=2), encoding='utf-8')
print(json.dumps(dict(path=path,revision=revision)), flush=True)
