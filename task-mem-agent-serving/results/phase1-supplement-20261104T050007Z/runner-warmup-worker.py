import json,sys,time
from pathlib import Path
from tau2 import cli
from tau2.registry import registry
env=registry.get_env_constructor(sys.argv[1])()
tasks=registry.get_tasks_loader(sys.argv[1])('train')
Path(sys.argv[2]).write_text(json.dumps({'domain':sys.argv[1],'loaded_tasks':len(tasks)}))
release=Path(sys.argv[3])
for _ in range(2400):
 if release.exists():break
 time.sleep(.1)
