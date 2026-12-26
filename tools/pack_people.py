"""Packs the MakeHuman base body, its joints and the shapes we use into src/script_to_video/data/people.npz.
All of it is CC0 (public domain): https://github.com/makehumancommunity/makehuman, LICENSE.ASSETS.md
usage: python tools/pack_people.py path/to/makehuman/data"""
import json
import pathlib
import sys

import numpy as np

root = pathlib.Path(sys.argv[1])
PARTS = {"body": "skin", "helper-l-eye": "eye_l", "helper-r-eye": "eye_r", "helper-l-eyelashes-2": "lash", "helper-r-eyelashes-2": "lash"}
SIDED = ["pelvis", "clavicle", "shoulder01", "upperarm01", "upperarm02", "lowerarm01", "lowerarm02", "wrist", "upperleg01", "upperleg02",
         "lowerleg01", "lowerleg02", "foot", *(f"finger{i}-{j}" for i in range(1, 6) for j in range(1, 4))]
BONES = ["root", "spine05", "spine04", "spine03", "spine02", "spine01", "neck01", "neck02", "neck03", "head", *(f"{b}.{s}" for s in "LR" for b in SIDED)]
SKIP = ("armslegs", "torso", "hip", "stomach", "pelvis", "measure", "bodyshapes")


def wanted(name):
    if name.split("/")[0] in SKIP:
        return False
    return "universal" not in name or not any(k in name for k in ("child", "maxmuscle", "baby"))


V, F, group = [], {}, None
for line in open(root/"3dobjs/base.obj"):
    p = line.split()
    if p and p[0] == "v":
        V.append([float(x) for x in p[1:4]])
    elif p and p[0] == "g":
        group = PARTS.get(p[1])
    elif p and p[0] == "f" and group:
        F.setdefault(group, []).append([int(x.split("/")[0]) - 1 for x in p[1:]])
V = np.array(V)
rig = json.load(open(root/"rigs/default.mhskel"))
joints = [rig["joints"][rig["bones"][b]["head"]] for b in BONES]
keep = np.unique(np.concatenate([np.array(f).ravel() for f in F.values()] + [np.array(j) for j in joints]))
new = np.full(len(V), -1)
new[keep] = np.arange(len(keep))
out = {"v": V[keep].astype("f4"), **{"f_" + k: new[np.array(f)].astype("i2") for k, f in F.items()}}

W = np.zeros((len(V), len(BONES)))                          # small bones (face, toes) count for the larger one they hang on
for b, rows in json.load(open(root/"rigs/default_weights.mhw"))["weights"].items():
    while b not in BONES:
        b = rig["bones"][b]["parent"]
    for i, w in rows:
        W[int(i), BONES.index(b)] += w
W = W[keep]
top = np.argsort(-W, 1)[:, :4]
w = np.take_along_axis(W, top, 1)
at = np.cumsum([0] + [len(j) for j in joints])
out.update(bones=np.array(BONES), joint_at=at, joint_v=new[np.concatenate(joints)].astype("i2"), bone=top.astype("i1"),
           weight=(w/np.maximum(w.sum(1, keepdims=True), 1e-9)).astype("f2"))
names, at, idx, val = [], [0], [], []
for t in sorted((root/"targets").rglob("*.target")):
    name = str(t.relative_to(root/"targets").with_suffix(""))
    if not wanted(name):
        continue
    rows = [line.split() for line in open(t) if line.strip() and line[0] != "#"]
    rows = [(new[int(r[0])], *map(float, r[1:4])) for r in rows if new[int(r[0])] >= 0]
    names.append(name)
    idx += [r[0] for r in rows]
    val += [r[1:] for r in rows]
    at.append(len(idx))
np.savez_compressed("src/script_to_video/data/people.npz", names=np.array(names), at=np.array(at), idx=np.array(idx, "i2"), val=np.array(val, "f2"), **out)
print(len(keep), "points,", len(names), "shapes,", len(BONES), "bones")
