"""Read-only verification of the submission snapshot. No trajectory is executed."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--load-model', action='store_true', help='Load URDF in PyBullet DIRECT, without stepping the simulation')
    args = parser.parse_args()
    manifest = json.loads((ROOT/'evidence'/'file_manifest.json').read_text(encoding='utf-8'))
    for rel, expected in manifest.items():
        actual = hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError('Snapshot hash mismatch: '+rel)
    print('PASS: archived snapshot hashes match (%d files)' % len(manifest))
    for mesh in ET.parse(ROOT/'panda_pybullet.urdf').iter('mesh'):
        path = ROOT/mesh.attrib['filename']
        if not path.is_file(): raise FileNotFoundError(path)
        if Path(mesh.attrib['filename']).is_absolute(): raise RuntimeError('Non-portable model path')
    print('PASS: all model mesh references are relative and available')
    trace = list(csv.DictReader((ROOT/'evidence'/'reconstructed_eight_rounds.csv').open(encoding='utf-8-sig')))
    for row in trace:
        data_path=ROOT/row['Raw_CSV']
        with data_path.open(encoding='utf-8-sig',newline='') as f:
            count=sum(1 for _ in csv.DictReader(f))
        if count != 2160:raise RuntimeError('Incomplete CSV: '+str(data_path))
        if count != int(row['Sample_Count']):raise RuntimeError('Sample count mismatch')
    print('PASS: eight reconstructed candidate records each have 2160 samples')
    print('NOTE: round mapping was reconstructed from file timestamps and ranking; no historical console log was found.')
    if args.load_model:
        import pybullet as p
        cid=p.connect(p.DIRECT)
        try:
            robot=p.loadURDF(str(ROOT/'panda_pybullet.urdf'),useFixedBase=True)
            joints=[p.getJointInfo(robot,i) for i in range(p.getNumJoints(robot))]
            revolute=[j for j in joints if j[2]==p.JOINT_REVOLUTE]
            if len(revolute)<7:raise RuntimeError('Fewer than seven revolute joints')
            print('PASS: URDF loads in DIRECT; revolute joints=%d; first-joint max effort=%g' % (len(revolute),revolute[0][10]))
        finally:p.disconnect(cid)
    print('Verification finished. No new control experiment was run.')

if __name__=='__main__': main()
