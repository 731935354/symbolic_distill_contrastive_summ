#!/usr/bin/env python3
"""Run the independent MLE pipeline sequentially, with per-stage logs and safe resume."""
from __future__ import annotations
import argparse
import fcntl
import subprocess
import sys
from common import PACKAGE, REPOSITORY, now, run_dir, write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['pilots','experiments','all'], default='all')
    parser.add_argument('--device', default='cuda:0')
    args=parser.parse_args()
    commands=[]
    if args.phase in ('pilots','all'):
        for size in ('small','base'):
            commands.append((size,'pilot',['pilot','--model',size,'--seed','42','--device',args.device],True))
    if args.phase in ('experiments','all'):
        for size in ('small','base'):
            for stage in ('train','predict','alignscore','unieval','rouge','stress'):
                command = ['score','--metric',stage] if stage in ('alignscore','unieval','rouge') else [stage]
                command += ['--model',size,'--seed','42','--device','cpu' if stage=='rouge' else args.device]
                commands.append((size,stage,command,False))
        commands.append(('both','analyze',['analyze','--seed','42'],False))
    (PACKAGE/'logs').mkdir(exist_ok=True)
    with (PACKAGE/'.pipeline.lockfile').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state={'started':now(),'phase':args.phase,'device':args.device,'completed':[],'status':'running'}
        for size,stage,command,pilot in commands:
            if stage in ('train','pilot') and (run_dir(size,pilot=pilot)/'config.json').exists():
                command.append('--resume')
            log=PACKAGE/'logs'/f'{size}.{stage}.log'
            state['active']={'model':size,'stage':stage,'log':str(log.relative_to(PACKAGE))}
            write_json(PACKAGE/'logs'/'pipeline_state.json',state)
            print(f'{now()} {size}: {stage} -> {log.name}',flush=True)
            with log.open('a',encoding='utf-8') as stream:
                stream.write(f'\nCommand started {now()}: {command}\n'); stream.flush()
                completed=subprocess.run([sys.executable,str(PACKAGE/'run.py'),*command],
                                         cwd=REPOSITORY,stdout=stream,stderr=subprocess.STDOUT)
            if completed.returncode:
                state.update(status='failed',finished=now(),exit_code=completed.returncode)
                write_json(PACKAGE/'logs'/'pipeline_state.json',state)
                print(f'Failed: inspect {log}',file=sys.stderr)
                return completed.returncode
            state['completed'].append({'model':size,'stage':stage,'finished':now()})
        state.update(status='completed',finished=now(),active=None)
        write_json(PACKAGE/'logs'/'pipeline_state.json',state)
        print('Requested execution stages finished. Review report/example interpretations before check --stage complete.',flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
