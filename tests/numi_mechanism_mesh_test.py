"""The triangle stream must reproduce compiled vertices and corner normals exactly."""
import argparse
from pathlib import Path
import struct
import subprocess
import tempfile

import mujoco as mj
import numpy as np


def verify(helper, xml, root):
    model = mj.MjModel.from_xml_path(str(xml))
    packed, surface = root / "model.mjb", root / "mesh.bin"
    output = subprocess.check_output([helper, "--compile-mechanism", xml, packed], text=True)
    assert ("requires_mujoco_noslip" in output) == bool(model.opt.noslip_iterations)
    subprocess.run([helper, "--preview-meshes", packed, surface], check=True)
    distinct = set(model.geom_dataid[model.geom_type == mj.mjtGeom.mjGEOM_MESH])
    with surface.open("rb") as f:
        assert f.read(4) == b"NMP1"
        ng, nm = struct.unpack("<II", f.read(8))
        assert ng == model.ngeom and nm == len(distinct)
        slot_to_mesh = {}
        for g in range(ng):
            slot, group, *rgba = struct.unpack("<II4f", f.read(24))
            assert group == model.geom_group[g]
            color = model.geom_rgba[g]
            if model.geom_matid[g] >= 0 and np.array_equal(color, [.5, .5, .5, 1]):
                color = model.mat_rgba[model.geom_matid[g]]
            np.testing.assert_array_equal(rgba, color)
            if model.geom_type[g] == mj.mjtGeom.mjGEOM_MESH:
                assert slot < nm and slot_to_mesh.setdefault(slot, model.geom_dataid[g]) == model.geom_dataid[g]
            else:
                assert slot == 0xffffffff
        faces = 0
        for slot in range(nm):
            vertex_count, index_count = struct.unpack("<II", f.read(8))
            vertices = np.frombuffer(f.read(vertex_count*24), "<f4").reshape((-1, 6))
            indices = np.frombuffer(f.read(index_count*4), "<u4")
            m = slot_to_mesh[slot]
            first, count = model.mesh_faceadr[m], model.mesh_facenum[m]
            faces += count
            assert index_count == count*3 and indices.max() < vertex_count
            v = model.mesh_face[first:first+count].ravel() + model.mesh_vertadr[m]
            n = model.mesh_facenormal[first:first+count].ravel() + model.mesh_normaladr[m]
            np.testing.assert_array_equal(vertices[indices, :3], model.mesh_vert[v])
            np.testing.assert_array_equal(vertices[indices, 3:], model.mesh_normal[n])
        assert not f.read(1)
    print(f"{xml.name}: {ng} geoms, {nm} distinct meshes, {faces} distinct triangles")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("helper", type=Path)
    parser.add_argument("models", nargs="*", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        fixture = root / "shared.xml"
        fixture.write_text('''<mujoco><option noslip_iterations="1"/><asset>
          <material name="brass" rgba=".9 .7 .1 1"/>
          <mesh name="tet" vertex="0 0 0  1 0 0  0 .5 0  0 0 1" scale=".08 .05 .14"/>
          </asset><worldbody><geom type="plane" size="1 1 .01"/>
          <body pos="0 0 .3"><joint type="hinge"/>
          <geom type="mesh" mesh="tet" material="brass" group="2"/>
          <geom type="mesh" mesh="tet" pos=".1 0 0" rgba=".2 .3 .4 1" group="3"/>
          </body></worldbody></mujoco>''')
        for xml in [fixture, *args.models]:
            verify(args.helper.resolve(), xml.resolve(), root)
