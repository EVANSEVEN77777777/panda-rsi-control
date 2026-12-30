"""Create a separate warm-start workspace. Never alters the submission snapshot."""
from pathlib import Path
from datetime import datetime
import csv
import shutil

def main():
    root=Path(__file__).resolve().parent
    dest=root.parent/('panda-rsi-replay-'+datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    dest.mkdir()
    for name in ['run_rsi_loop.py','rsi_optimizer.py','analyze_all_experiments.py','test_pid_smooth.py',
                 'test_pid_smooth_baseline.py','validate_rsi_repeatability.py','panda_pybullet.urdf','requirements.txt']:
        shutil.copy2(root/name,dest/name)
    shutil.copytree(root/'assets',dest/'assets')
    for group in ['kp','ki','kd','rsi']:shutil.copytree(root/'experiments'/group,dest/'experiments'/group)
    trace=list(csv.DictReader((root/'evidence'/'reconstructed_eight_rounds.csv').open(encoding='utf-8-sig')))
    excluded={Path(r['Raw_CSV']).name for r in trace}
    # Keep only the preceding history. Omit reconstructed new rounds during copying.
    for file in (dest/'experiments'/'rsi').glob('*.csv'):
        if file.name in excluded:file.unlink()
    for name in ['analysis_results','rsi_results']:(dest/name).mkdir()
    print('Prepared replay workspace: '+str(dest))
    print('No simulation was run. Open this folder in a terminal, then run:')
    print('python run_rsi_loop.py')
    print('To retain new runtime evidence in PowerShell:')
    print('python run_rsi_loop.py | Tee-Object -FilePath run_log.txt')
    print('This is a fresh attempt from reconstructed earlier history; exact parameter identity is not guaranteed.')

if __name__=='__main__':main()
