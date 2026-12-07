"""Shared, offline-first PiPER depth and causal CAN processing primitives."""
import math
import struct
import numpy as np

TARGET_IDS=(0x155,0x156,0x157,0x159)
FEEDBACK_IDS=(0x2a5,0x2a6,0x2a7,0x2a8)
ALL_IDS=TARGET_IDS+FEEDBACK_IDS

def decode_v3(record):
    """Return raw values and mode for a standard supported CAN frame, or None."""
    ident=record['arbitration_id']
    if ident not in ALL_IDS or any(record.get(x,False) for x in ('is_extended_id','is_remote_frame','is_error_frame')):
        return None
    payload=bytes.fromhex(record['data_hex'])
    if len(payload)!=8 or record.get('dlc')!=8:
        return None
    values=struct.unpack('>i',payload[:4]) if ident in (0x159,0x2a8) else struct.unpack('>ii',payload)
    mode=payload[6] if ident==0x159 else payload[7] if ident==0x2a8 else None
    return ident,int(record['host_monotonic_ns']),values,mode

def historical_indices(stamps,grid,max_age_ms):
    stamps=np.asarray(stamps,dtype=np.int64);grid=np.asarray(grid,dtype=np.int64)
    if not len(stamps):
        return np.full(len(grid),-1,dtype=np.int64),np.zeros(len(grid),dtype=bool)
    if np.any(np.diff(stamps)<0):raise ValueError('Out-of-order source timestamps')
    indices=np.searchsorted(stamps,grid,side='right')-1
    valid=indices>=0
    valid[valid] &= (grid[valid]-stamps[indices[valid]])<=int(max_age_ms*1e6)
    return indices,valid

def action_vector(streams,indices,t,ids):
    output=[]
    for ident in ids:
        _,values,mode=streams[ident][int(indices[ident][t])]
        if ident==0x159 and mode not in (0,1,2,3):raise ValueError('Gripper command is not width mode')
        if ident==0x2a8 and mode!=0:raise ValueError('Gripper feedback is not width mode')
        scale=1e-6 if ident in (0x159,0x2a8) else math.pi/180000
        output.extend(v*scale for v in values)
    return np.asarray(output,dtype=np.float32)

def depth_to_points(depth,intrinsics,depth_scale,seed,n_points=512,z_min=.15,z_max=1.5,pixel_roi=None):
    """Pinhole deprojection to fixed-camera frame; rejects unsupported distortion."""
    if any(intrinsics['coeffs']):raise ValueError('Nonzero depth distortion requires calibrated SDK projection')
    z=np.asarray(depth,dtype=np.float32)*float(depth_scale)
    valid=(z>=z_min)&(z<=z_max)&np.isfinite(z)
    if pixel_roi is not None:
        x0,y0,x1,y1=map(int,pixel_roi)
        if not (0<=x0<x1<=z.shape[1] and 0<=y0<y1<=z.shape[0]):raise ValueError('Invalid depth-pixel ROI')
        area=np.zeros_like(valid);area[y0:y1,x0:x1]=True;valid &= area
    flat=np.flatnonzero(valid)
    if len(flat)<n_points:raise ValueError('Not enough valid depth points')
    selected=np.random.default_rng(seed).choice(flat,n_points,replace=False)
    v,u=np.unravel_index(selected,z.shape);depths=z[v,u]
    return np.stack(((u-intrinsics['ppx'])*depths/intrinsics['fx'],
                     (v-intrinsics['ppy'])*depths/intrinsics['fy'],depths),axis=-1).astype(np.float32)
