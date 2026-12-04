"""Reclaim superseded generations only after time AND process-lifetime barriers.

Replacing a value only publishes a generation and timestamps the predecessor.
No reader pin or distributed lock is needed. The fleet supplies an immutable
watermark: every possibly reading attempt started before that instant has
acknowledged physical exit or its node has terminated. Three hours alone
is insufficient on a mount with uninterruptible reads.
"""
import argparse
import os
from pathlib import Path
import time

THREE_HOURS=3*3600
# Only fleet type-check tasks read this prefix. GPU record, compiler bundle and
# native session prefixes have additional readers outside the CI ledger.
CI_ONLY = ('tools-types',)


def trim(store: Path,now:float,readers_after:float):
    cutoff=min(now-THREE_HOURS,readers_after);bytes_=count=0
    for walk,dirs,_ in os.walk(store,followlinks=False):
        entries=[n for n in dirs if n.endswith('.v')];dirs[:]=[n for n in dirs if n not in entries]
        for name in entries:
            directory=Path(walk)/name;files=list(directory.iterdir());versions=[p for p in files if p.name.isdigit()]
            current=max(versions,key=lambda p:int(p.name),default=None)
            for path in versions:
                if path==current:continue
                marker=path.with_suffix('.superseded')
                # Existing historical objects, or a writer killed just after publishing its new
                # generation. Observation of supersession NOW is conservative, never backdated.
                try:
                    stamp=marker.read_text().strip()
                except FileNotFoundError:
                    try:
                        with marker.open('x') as f:f.write(str(time.time_ns()))
                    except FileExistsError:continue
                    continue
                if not stamp:continue  # marker creation in progress; fail closed
                when=int(stamp)/1_000_000_000
                if when>=cutoff:continue
                try:
                    size=path.stat().st_size;path.unlink()
                except FileNotFoundError:continue
                marker.unlink(missing_ok=True);count+=1;bytes_+=size
    return count,bytes_


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--readers-after',type=float,required=True);a=p.parse_args()
    if a.root.resolve()!=Path('/lambda/nfs/dew-ci/store'):p.error('only the fleet cache may be trimmed')
    now=time.time();counts=[trim(a.root/prefix,now,a.readers_after) for prefix in CI_ONLY]
    print(sum(n for n,_ in counts),sum(size for _,size in counts))

if __name__=='__main__':main()
