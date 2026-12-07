"""Versioned, offline-only conversion with separate command/state provenance."""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path

import h5py
import numpy as np
from numba import njit

from piper_processing import ALL_IDS, TARGET_IDS, FEEDBACK_IDS, decode_v3, historical_indices, action_vector, depth_to_points
from prepare_piper_pilot import check_file, sha256

ROOT = Path(__file__).resolve().parents[2]


@njit(cache=True)
def farthest_indices(points, count):
    distances = np.full(len(points), np.inf, dtype=np.float32)
    chosen = np.empty(count, dtype=np.int64)
    index = 0
    for i in range(count):
        chosen[i] = index
        farthest = -1.0
        next_index = 0
        for j in range(len(points)):
            d = 0.0
            for k in range(3):
                d += (points[j, k] - points[index, k]) ** 2
            distances[j] = min(distances[j], d)
            if distances[j] > farthest:
                farthest = distances[j]
                next_index = j
        index = next_index
    return chosen


def sample_cloud(depth, info, cfg, seed):
    candidates = depth_to_points(depth, info['depth_intrinsics'], info['depth_scale_m'], seed,
        cfg['fps_candidates'], cfg['depth_min_m'], cfg['depth_max_m'], cfg['depth_pixel_roi'])
    return candidates[farthest_indices(candidates, cfg['point_count'])]


def episode_splits(episodes, cfg):
    expected = cfg.get('expected_episodes', 50)
    if len(episodes) != expected:
        raise ValueError('Frozen campaign expects '+str(expected)+' episodes, found '+str(len(episodes)))
    n_val = int(cfg.get('validation_episodes', 5))
    n_test = int(cfg.get('test_episodes', 5))
    if min(n_val, n_test) < 1 or n_val+n_test >= len(episodes):
        raise ValueError('Episode-level splits must all be nonempty')
    order = np.random.default_rng(cfg['split_seed']).permutation(len(episodes))
    return {int(i): ('validation' if j<n_val else 'test' if j<n_val+n_test else 'train')
            for j, i in enumerate(order)}


def convert_episode(ep, cfg, output):
    specs = json.loads((ep/'transfer-manifest.json').read_text())['files']
    hashes = {n: check_file(ep, n, specs) for n in ('metadata.json', 'review.json', 'qc.json', 'can.jsonl')}
    meta = json.loads((ep/'metadata.json').read_text())
    if not meta['complete'] or json.loads((ep/'review.json').read_text())['outcome'] != 'success' or json.loads((ep/'qc.json').read_text()).get('errors'):
        raise ValueError('Incomplete or unsuccessful source: '+ep.name)
    cameras = [c for c in meta['cameras'] if c['mount'] == cfg['camera_mount']]
    if len(cameras) != 1 or cameras[0]['info']['serial'] != cfg['expected_camera_serial']:
        raise ValueError('Unexpected fixed camera identity')
    cam = cameras[0]
    hashes[cam['file']] = check_file(ep, cam['file'], specs)
    streams = {i: [] for i in ALL_IDS}
    status = collections.Counter(); modes = collections.Counter(); invalid = 0
    gripper_targets = []; gripper_feedback = []
    for line in (ep/'can.jsonl').open():
        record = json.loads(line)
        parsed = decode_v3(record)
        if parsed is None:
            if record['arbitration_id'] in ALL_IDS: invalid += 1
            continue
        ident, t, values, mode = parsed
        streams[ident].append((t, values, mode))
        if ident == 0x159: status[mode] += 1; gripper_targets.append(values[0]*1e-6)
        if ident == 0x2a8: modes[mode] += 1; gripper_feedback.append(values[0]*1e-6)
    if any(not v for v in streams.values()): raise ValueError('Missing required CAN stream')
    with h5py.File(ep/cam['file'], 'r') as h:
        n = min(int(h.attrs.get('valid_frames', len(h['depth_raw']))), len(h['depth_raw']), len(h['host_monotonic_ns']))
        stamps = h['host_monotonic_ns'][:n]
        if len(stamps) < 4 or np.any(np.diff(stamps) <= 0): raise ValueError('Nonmonotone camera timestamps')
        grid = np.arange(int(stamps[0]), int(stamps[-1])+1, int(1e9/cfg['sampling_hz']), dtype=np.int64)
        frames, mask = historical_indices(stamps, grid, cfg['camera_max_age_ms'])
        indices = {}; ages = {}
        for ident in ALL_IDS:
            t = np.asarray([x[0] for x in streams[ident]], dtype=np.int64)
            index, valid = historical_indices(t, grid, cfg['feedback_max_age_ms'] if ident in FEEDBACK_IDS else cfg['target_max_age_ms'])
            indices[ident] = index; mask &= valid
            ages[hex(ident)] = (grid-t[index])/1e6
        # Only enabled width commands and width feedback are eligible. Disabled,
        # angle, and set-zero events must never become ordinary action targets.
        for i in np.flatnonzero(mask):
            if streams[0x159][indices[0x159][i]][2] != 1 or streams[0x2a8][indices[0x2a8][i]][2] != 0:
                mask[i] = False
        starts = np.asarray([i for i in range(len(grid)-3) if mask[i:i+4].all()], dtype=np.int64)
        if not len(starts): raise ValueError('No complete fresh windows: '+ep.name)
        used_grid = np.unique(np.concatenate((starts, starts+1)))
        clouds = {}
        salt = int.from_bytes(hashlib.sha256(ep.name.encode()).digest()[:4], 'big')
        for i in used_grid:
            f = int(frames[i])
            if f not in clouds: clouds[f] = sample_cloud(h['depth_raw'][f], cam['info'], cfg, cfg['split_seed']+salt+f)
        state = np.asarray([action_vector(streams, indices, i, FEEDBACK_IDS) if mask[i] else np.zeros(7) for i in range(len(grid))], dtype=np.float32)
        target = np.asarray([action_vector(streams, indices, i, TARGET_IDS) if mask[i] else np.zeros(7) for i in range(len(grid))], dtype=np.float32)
        obs_indices = starts[:, None]+np.arange(2)
        action_indices = starts[:, None]+np.arange(4)
        data = dict(point_cloud=np.asarray([[clouds[int(frames[i])] for i in row] for row in obs_indices], dtype=np.float32),
            state=state[obs_indices], action=target[action_indices], grid_host_ns=grid[action_indices],
            camera_frame_index=frames[obs_indices],
            gripper_target_out_of_nominal=((target[action_indices, 6]<0)|(target[action_indices, 6]>.1)))
    for key in ('state', 'action', 'point_cloud'):
        if not np.isfinite(data[key]).all(): raise ValueError('Nonfinite '+key)
    name = ep.name+'.npz'; tmp = output/(name+'.tmp')
    with tmp.open('wb') as f: np.savez_compressed(f, **data)
    os.replace(tmp, output/name)
    def width_report(values):
        x=np.asarray(values); return {'frames':len(x), 'min_m':float(x.min()), 'max_m':float(x.max()), 'below_zero':int((x<0).sum()), 'above_100mm':int((x>.1).sum())}
    return {'episode':ep.name, 'derived_file':name, 'derived_sha256':sha256(output/name), 'windows':len(starts),
        'source_file_sha256':hashes, 'raw_firmware_field':meta.get('robot_firmware'), 'camera_info':cam['info'],
        'target_status_codes':dict(status), 'feedback_modes':dict(modes), 'invalid_relevant_frames':invalid,
        'gripper_target':width_report(gripper_targets), 'gripper_feedback':width_report(gripper_feedback),
        'flagged_window_action_entries':int(data['gripper_target_out_of_nominal'].sum()),
        'candidate_grid_points':len(grid), 'valid_grid_points':int(mask.sum()), 'discarded_grid_points':int((~mask).sum()),
        'can_max_gap_seconds':{hex(k):float(np.diff([x[0] for x in v]).max()/1e9) for k,v in streams.items()},
        'eligible_age_ms_p99':{k:float(np.percentile(v[mask],99)) for k,v in ages.items()},
        'depth_frame_gaps_recorded':cam.get('frame_gaps'), 'hardware_accepted':False}


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--config',type=Path,default=ROOT/'configs/piper_cube_real.json')
    ap.add_argument('--output',type=Path,required=True); args=ap.parse_args()
    cfg=json.loads(args.config.read_text()); output=args.output.resolve()
    allowed=(ROOT/'experiments/data/real_world/ortho2policy/processed').resolve()
    if allowed not in output.parents: raise ValueError('Output outside processed data')
    output.mkdir(parents=True,exist_ok=True)
    cfg_hash=sha256(args.config)
    marker=output/'conversion_config.sha256'
    if marker.exists() and marker.read_text().strip()!=cfg_hash: raise ValueError('Different conversion config')
    marker.write_text(cfg_hash+'\n')
    raw=ROOT/'experiments/data/real_world/ortho2policy/raw'/cfg['task']
    if cfg.get('source_episode_ids'):
        names=cfg['source_episode_ids']
        if len(set(names))!=len(names) or any(Path(n).name!=n or not n.startswith('episode_') for n in names):
            raise ValueError('Invalid frozen source episode IDs')
        episodes=[raw/n for n in sorted(names)]
    else:
        episodes=sorted(p for p in raw.glob('episode_*') if (p/'transfer-manifest.json').is_file())
    splits=episode_splits(episodes,cfg)
    correction_path=ROOT/'experiments/metadata/piper_task_corrections_20261105.json'
    corrections=json.loads(correction_path.read_text())['corrections'] if correction_path.exists() else []
    rows=[]
    for i,ep in enumerate(episodes):
        meta=json.loads((ep/'metadata.json').read_text())
        effective=meta.get('task_id')
        for correction in corrections:
            if ep.name.startswith(correction['episode_prefix']): effective=correction['effective_task_id']
        if effective!=cfg['task']: raise ValueError('Raw/effective task mismatch: '+ep.name)
        receipt=output/(ep.name+'.json')
        if receipt.exists():
            row=json.loads(receipt.read_text())
            if sha256(output/row['derived_file'])!=row['derived_sha256']: raise ValueError('Derived file hash changed')
        else:
            row=convert_episode(ep,cfg,output); row['split']=splits[i]
            row['effective_task_id']=effective
            receipt.write_text(json.dumps(row,indent=2)+'\n')
        if row['split']!=splits[i]: raise ValueError('Split changed')
        rows.append(row); print(json.dumps({'episode':ep.name,'split':row['split'],'windows':row['windows']}),flush=True)
    manifest={'schema':'piper_real_candidate_v1','config':cfg,'config_sha256':cfg_hash,'episodes':rows,
        'windows_by_split':{s:sum(r['windows'] for r in rows if r['split']==s) for s in ('train','validation','test')},
        'supplemental_evidence_sha256':sha256(ROOT/'experiments/metadata/piper_windows_verification_20261104.json'),
        'hardware_accepted':False,'full_consumed_source_sha256_verified':True,'raw_metadata_modified':False}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest['windows_by_split']),flush=True)


if __name__=='__main__':main()
