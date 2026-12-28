import contextlib
import os
import sys
from pathlib import Path

import numpy as np


# Texture types in Assimp's numbering (aiTextureType). 0 = none given.
_COLOUR_MAPS = (0, 1, 12)           # none, diffuse, base colour
_GLOW_MAPS   = (4, 14)              # emissive, emission colour
_METAL_MAPS  = (15, 27)             # metalness, glTF metallic-roughness


def _properties(mat):
    """List a pyassimp material as (name, texture type, value).
    dict.items() is deliberate: pyassimp's own items() drops the texture type."""
    out = []
    for key, value in dict.items(mat.properties):
        name, kind = key[:2] if isinstance(key, tuple) else (key, 0)
        out.append((name, kind, value))
    return out


def _texture_path(props, kinds):
    """Path of the material's first texture of one of these types, or None."""
    for name, kind, value in props:
        if name.split('.')[-1] == 'file' and kind in kinds and isinstance(value, str):
            return value
    return None


def _map_material(props):
    """
    Extract PBR properties from _properties(material).
    Returns (base_colour, roughness, metalness, transmission, emission).
    """
    def get(name):
        # Exact name first: FBX files also carry raw copies such as 'Diffuse'
        for same in (lambda n: n == name, lambda n: n.lower() == name.lower()):
            for n, kind, value in props:
                if kind == 0 and same(n):
                    return np.array(value, dtype=np.float32).flatten()
        return None

    def number(name, default):
        value = get(name)
        return default if value is None else float(np.clip(value[0], 0.0, 1.0))

    def rgb(name, default):
        value = get(name)
        return np.full(3, default, dtype=np.float32) if value is None else value[:3]

    metalness = number("metallicFactor", 0.0)
    roughness = number("roughnessFactor", 1.0)
    shininess = get("shininess")
    if get("metallicFactor") is None and shininess is not None and shininess[0] > 0:
        # Older material without PBR values: estimate them from its shininess
        metalness = min(1.0, float(shininess[0]) / 200.0)
        roughness = max(0.05, 1.0 - float(shininess[0]) / 128.0)
    if _texture_path(props, _METAL_MAPS):
        # The real values are in a map, which we can't read. The factor is then usually
        # just 1.0, and using it would turn the whole part into metal.
        metalness = 0.0

    transmission = 1.0 - number("opacity", 1.0)
    return rgb("diffuse", 1.0), roughness, metalness, transmission, rgb("emissive", 0.0)


def _import_pyassimp():
    """Import pyassimp, which needs the separate Assimp library. On Windows it searches PATH for it."""
    if sys.platform == "win32":
        folders = [str(Path(__file__).resolve().parent.parent / "native" / "assimp"),
                   *(rf"{drive}:\msys64\ucrt64\bin" for drive in "CD")]
        os.environ["PATH"] = os.pathsep.join([*folders, os.environ.get("PATH", "")])
    try:
        import pyassimp
    except ModuleNotFoundError:
        raise SystemExit("This model format needs pyassimp. Run: pip install pyassimp") from None
    except BaseException as error:  # pyassimp's error isn't an Exception, and can't be imported without the library
        if "library not found" not in str(error):
            raise
        raise SystemExit("This model format needs the Assimp library, which pip doesn't install.\n"
                         "  Windows: put assimp.dll in native/assimp (see README.md)\n"
                         "  Kaggle, Colab, Ubuntu: apt-get install -y libassimp5\n"
                         "  macOS: brew install assimp\n"
                         "Or use an .obj model, which needs nothing extra.") from None
    return pyassimp


@contextlib.contextmanager
def _open_model(pyassimp, filepath, processing):
    """pyassimp.load() with a clear message. It only reads the file when the `with` block starts."""
    try:
        with pyassimp.load(filepath, processing=processing) as scene:
            yield scene
    except pyassimp.errors.AssimpError as error:
        raise SystemExit(f"Assimp can't read {filepath}: {error}\n"
                         "It may be damaged, or not a supported format (.obj, .fbx, .glb, .gltf, .blend)") from None


class Mesh:
    """A model loaded from disk.

    tris: dict of per-triangle arrays, named as in scene.py (tri_v0, tri_colour, ...)
    textures: list of (H, W, 3) float images; tri_tex_id and tri_emis_tex_id index it
    """
    def __init__(self, filepath: str, colour: np.ndarray,
                 roughness=1.0, metalness=0.0, transmission=0.0, emission=None,
                 scale=1.0, translate=None, ignore_fbx_materials=False):
        import os, cv2
        self.colour = colour
        _z3 = np.zeros(3, dtype=np.float32)
        self.emission = emission if emission is not None else _z3

        vertices, faces, face_normals, normals, normal_faces, face_mats, uvs, uv_faces, tex_paths, tex_preloaded = \
            self._load_file(filepath, scale, np.zeros(3) if translate is None else translate)

        # Load texture images — only keep ones that actually load; failed → tex_id -1
        basedir = os.path.dirname(os.path.abspath(filepath))
        self.textures = []
        tex_id_remap = {}  # original index in tex_paths → new index in self.textures
        for i, p in enumerate(tex_paths or []):
            img = None
            if p in tex_preloaded:
                img = tex_preloaded[p]
            else:
                full = p if os.path.isabs(p) else os.path.join(basedir, p)
                raw  = cv2.imread(full) if os.path.exists(full) else None
                if raw is not None:
                    img = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                else:
                    print(f"[Mesh] Warning: texture not found: {full!r} — using material colour")
            if img is not None:
                tex_id_remap[i] = len(self.textures)
                self.textures.append(img)

        # Per-face texture IDs — remap to pruned list; missing ones become -1
        n_faces = len(faces)
        if face_mats is not None and 'tex_id' in face_mats:
            raw_ids      = face_mats['tex_id'].astype(np.int32)
            face_tex_ids = np.full(n_faces, -1, dtype=np.int32)
            for old_id, new_id in tex_id_remap.items():
                face_tex_ids[raw_ids == old_id] = new_id
        elif tex_paths and self.textures:
            face_tex_ids = np.zeros(n_faces, dtype=np.int32)
        else:
            face_tex_ids = np.full(n_faces, -1, dtype=np.int32)

        # Per-face emission texture IDs — same remapping
        if face_mats is not None and 'emis_tex_id' in face_mats:
            raw_emis_ids      = face_mats['emis_tex_id'].astype(np.int32)
            face_emis_tex_ids = np.full(n_faces, -1, dtype=np.int32)
            for old_id, new_id in tex_id_remap.items():
                face_emis_tex_ids[raw_emis_ids == old_id] = new_id
            # Glow picture missing: don't let the whole part glow white instead
            face_mats['emission'][(raw_emis_ids >= 0) & (face_emis_tex_ids < 0)] = 0.0
        else:
            face_emis_tex_ids = np.full(n_faces, -1, dtype=np.int32)

        smooth = normal_faces is not None
        print(f"[Mesh] {filepath}: {len(faces):,} triangles ({'smooth' if smooth else 'flat'} normals), "
              f"{len([t for t in self.textures if t is not None])} texture(s)")

        if face_mats is None or ignore_fbx_materials:
            fill = lambda value: np.full(n_faces, value, dtype=np.float32)
            face_mats = dict(colour=np.tile(colour, (n_faces, 1)), roughness=fill(roughness),
                             metalness=fill(metalness), transmission=fill(transmission),
                             emission=np.tile(self.emission, (n_faces, 1)))

        self.tris = dict(tri_normal=face_normals, tri_tex_id=face_tex_ids,
                         tri_emis_tex_id=face_emis_tex_ids)
        for name in ("colour", "roughness", "metalness", "transmission", "emission"):
            self.tris[f"tri_{name}"] = face_mats[name]

        # A face is smooth-shaded, or textured at a corner, only where the file has an index
        has_normals = normals is not None and normal_faces is not None
        smooth_face = (normal_faces >= 0).all(axis=1) if has_normals else np.zeros(n_faces, dtype=bool)
        self.tris["tri_has_smooth"] = smooth_face
        for k in range(3):
            self.tris[f"tri_v{k}"] = vertices[faces[:, k]]
            corner_normals = np.array(face_normals)
            if has_normals:
                corner_normals[smooth_face] = normals[normal_faces[smooth_face, k]]
            self.tris[f"tri_n{k}"] = corner_normals
            corner_uvs = np.zeros((n_faces, 2))
            if uvs is not None and uv_faces is not None:
                known = uv_faces[:, k] >= 0
                corner_uvs[known] = uvs[uv_faces[known, k]]
            self.tris[f"tri_uv{k}"] = corner_uvs

    @staticmethod
    def _parse_faces(lines):
        """
        Parse face lines. Returns (faces, normal_faces, uv_faces) as int32 arrays;
        normal_faces and uv_faces are None if absent.
        """
        face_lines = [l for l in lines if len(l) > 2 and l[0] == 'f' and l[1] == ' ']
        if not face_lines:
            return np.zeros((0, 3), dtype=np.int32), None, None

        sample = face_lines[0].split()[1:]
        n_verts = len(sample)

        if n_verts in (3, 4):
            sv = sample[0]
            if '//' in sv:
                fmt, norm_col, uv_col, comps = 'double_slash', 2, -1, 3
            elif '/' in sv:
                parts = sv.split('/')
                comps = len(parts)
                fmt = 'slash'
                norm_col = 2 if comps >= 3 else -1
                uv_col   = 1 if comps >= 2 else -1
            else:
                fmt, norm_col, uv_col, comps = 'pos_only', -1, -1, 1

            try:
                text = ' '.join(l[2:] for l in face_lines)
                if fmt == 'double_slash':
                    text = text.replace('//', ' 0 ')
                elif fmt == 'slash':
                    text = text.replace('/', ' ')

                data = np.fromstring(text, sep=' ', dtype=np.int32) - 1
                data = data.reshape(len(face_lines), n_verts, comps)

                pos = data[:, :, 0]
                nrm = data[:, :, norm_col] if norm_col >= 0 else None
                uvf = data[:, :, uv_col]   if uv_col  >= 0 else None

                if n_verts == 3:
                    faces        = pos.astype(np.int32)
                    normal_faces = nrm.astype(np.int32) if nrm is not None else None
                    uv_faces     = uvf.astype(np.int32) if uvf is not None else None
                else:
                    faces        = np.concatenate([pos[:, [0,1,2]], pos[:, [0,2,3]]], axis=0).astype(np.int32)
                    normal_faces = np.concatenate([nrm[:, [0,1,2]], nrm[:, [0,2,3]]], axis=0).astype(np.int32) if nrm is not None else None
                    uv_faces     = np.concatenate([uvf[:, [0,1,2]], uvf[:, [0,2,3]]], axis=0).astype(np.int32) if uvf is not None else None

                has_normals = normal_faces is not None and np.any(normal_faces >= 0)
                has_uvs     = uv_faces     is not None and np.any(uv_faces     >= 0)
                return faces, (normal_faces if has_normals else None), (uv_faces if has_uvs else None)

            except (ValueError, IndexError):
                pass

        face_list, normal_face_list, uv_face_list = [], [], []
        has_normals = has_uvs = False
        for line in face_lines:
            parts = line.split()[1:]
            pos_idx, norm_idx, uv_idx = [], [], []
            for p in parts:
                comp = p.split('/')
                pos_idx.append(int(comp[0]) - 1)
                if len(comp) >= 2 and comp[1]:
                    uv_idx.append(int(comp[1]) - 1);  has_uvs = True
                else:
                    uv_idx.append(-1)
                if len(comp) >= 3 and comp[2]:
                    norm_idx.append(int(comp[2]) - 1);  has_normals = True
                else:
                    norm_idx.append(-1)
            for i in range(1, len(pos_idx) - 1):
                face_list.append((pos_idx[0], pos_idx[i], pos_idx[i+1]))
                normal_face_list.append((norm_idx[0], norm_idx[i], norm_idx[i+1]))
                uv_face_list.append((uv_idx[0], uv_idx[i], uv_idx[i+1]))

        faces        = np.array(face_list,        dtype=np.int32)
        normal_faces = np.array(normal_face_list, dtype=np.int32) if has_normals else None
        uv_faces     = np.array(uv_face_list,     dtype=np.int32) if has_uvs     else None
        return faces, normal_faces, uv_faces

    @staticmethod
    def _parse_mtl(obj_path, mtllib_name):
        """Returns {mat_name: tex_path} from a .mtl file next to the .obj."""
        import os
        mtl_path = os.path.join(os.path.dirname(os.path.abspath(obj_path)), mtllib_name.strip())
        result = {}
        current = None
        try:
            with open(mtl_path) as f:
                for line in f:
                    parts = line.strip().split(None, 1)
                    if not parts:
                        continue
                    if parts[0] == 'newmtl' and len(parts) > 1:
                        current = parts[1].strip()
                    elif parts[0] in ('map_Kd', 'map_kd') and current and len(parts) > 1:
                        result[current] = parts[1].strip()
        except FileNotFoundError:
            pass
        return result

    @staticmethod
    def _load_file(filepath, scale, translate):
        if not os.path.isfile(filepath):
            raise SystemExit(f"Model not found: {filepath}\n"
                             'If the path has spaces, put quotes around it: "3D Models/car.glb"')
        ext = filepath.rsplit('.', 1)[-1].lower()
        if ext == 'obj':
            vertices, faces, face_normals, normals, normal_faces, uvs, uv_faces, tex_paths = \
                Mesh._load_obj(filepath, scale, translate)
            return vertices, faces, face_normals, normals, normal_faces, None, uvs, uv_faces, tex_paths, {}
        if ext == 'blend':
            return Mesh._load_blend(filepath, scale, translate)
        return Mesh._load_assimp(filepath, scale, translate)

    @staticmethod
    def _load_blend(filepath, scale, translate):
        import subprocess, tempfile, os, shutil
        blender = shutil.which("blender")
        if blender is None:
            raise RuntimeError("Blender not found. Install with: apt-get install -y blender")
        print(f"[Mesh] Reading {filepath} via Blender subprocess...")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_obj = os.path.join(tmpdir, "export.obj")
            script = (
                "import bpy\n"
                "bpy.ops.object.select_all(action='SELECT')\n"
                "try:\n"
                f"    bpy.ops.wm.obj_export(filepath={tmp_obj!r}, export_uv=True, export_normals=True, export_materials=True)\n"
                "except Exception:\n"
                f"    bpy.ops.export_scene.obj(filepath={tmp_obj!r}, use_uvs=True, use_normals=True, use_materials=True)\n"
            )
            script_path = os.path.join(tmpdir, "export.py")
            with open(script_path, "w") as f:
                f.write(script)
            result = subprocess.run(
                [blender, "--background", os.path.abspath(filepath), "--python", script_path],
                capture_output=True, text=True,
            )
            if result.returncode != 0:
                raise RuntimeError(f"Blender failed (exit {result.returncode}):\n{result.stderr[-2000:]}")
            vertices, faces, face_normals, normals, normal_faces, uvs, uv_faces, tex_paths = \
                Mesh._load_obj(tmp_obj, scale, translate)
        return vertices, faces, face_normals, normals, normal_faces, None, uvs, uv_faces, tex_paths, {}

    @staticmethod
    def _load_assimp(filepath, scale, translate):
        pyassimp = _import_pyassimp()
        import pyassimp.postprocess as pp
        print(f"[Mesh] Reading {filepath} via pyassimp...")
        processing = (
            pp.aiProcess_Triangulate |
            pp.aiProcess_GenSmoothNormals |
            pp.aiProcess_JoinIdenticalVertices |
            pp.aiProcess_PreTransformVertices
        )

        all_verts, all_faces, all_norms, all_uvs = [], [], [], []
        all_colours, all_roughness, all_metalness, all_transmission, all_emission, all_tex_ids, all_emis_tex_ids = [], [], [], [], [], [], []
        tex_paths = []
        tex_preloaded = {}
        path_to_id = {}
        vert_offset = 0
        has_uvs = False

        with _open_model(pyassimp, filepath, processing) as scene:
            if not scene.meshes:
                raise ValueError(f"No meshes found in {filepath}")

            # Extract embedded textures (path like "*0", "*1", ...)
            if hasattr(scene, 'textures') and scene.textures:
                import cv2 as _cv2, ctypes as _ct
                for i, etex in enumerate(scene.textures):
                    key = f"*{i}"
                    try:
                        n_bytes = etex.width if etex.height == 0 else etex.width * etex.height * 4
                        # etex.data is an empty array; the pixels are behind the C pointer
                        raw = _ct.string_at(etex.contents.pcData, n_bytes)
                        if etex.height == 0:
                            buf = np.frombuffer(raw, dtype=np.uint8)
                            img = _cv2.imdecode(buf, _cv2.IMREAD_COLOR)
                            if img is not None:
                                tex_preloaded[key] = _cv2.cvtColor(img, _cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                        else:
                            data_arr = np.frombuffer(raw, dtype=np.uint8).reshape(etex.height, etex.width, 4)
                            tex_preloaded[key] = data_arr[:, :, [2, 1, 0]].astype(np.float32) / 255.0
                    except Exception as e:
                        print(f"[Mesh] Warning: embedded texture *{i} failed: {e}")

            # Colour and glow textures used by any material
            materials = [_properties(mat) for mat in scene.materials]
            for props in materials:
                for path in (_texture_path(props, _COLOUR_MAPS), _texture_path(props, _GLOW_MAPS)):
                    if path and path not in path_to_id:
                        path_to_id[path] = len(tex_paths)
                        tex_paths.append(path)

            # Build world transform per mesh by walking the node tree
            mesh_ptr_to_idx = {id(m): i for i, m in enumerate(scene.meshes)}
            mesh_transforms = [np.eye(4)] * len(scene.meshes)
            node_stack = [(scene.rootnode, np.eye(4))]
            while node_stack:
                node, parent_transform = node_stack.pop()
                world = parent_transform @ np.array(node.transformation, dtype=np.float64).T
                for mesh_ref in node.meshes:
                    idx = mesh_ref if isinstance(mesh_ref, int) else mesh_ptr_to_idx.get(id(mesh_ref))
                    if idx is not None:
                        mesh_transforms[idx] = world
                for child in node.children:
                    node_stack.append((child, world))

            for mi, m in enumerate(scene.meshes):
                T = mesh_transforms[mi]
                verts_h = np.concatenate([m.vertices, np.ones((len(m.vertices), 1))], axis=1)
                verts   = (verts_h @ T[:3, :].T).astype(np.float64)
                R       = T[:3, :3]
                norms   = (np.array(m.normals, dtype=np.float64) @ R.T)
                faces_m = np.array(m.faces,    dtype=np.int32) + vert_offset
                n_verts = len(verts)
                n_faces = len(faces_m)

                props = materials[m.materialindex]
                colour, roughness, metalness, transmission, emission = _map_material(props)

                # Per-vertex UVs (channel 0)
                if m.texturecoords is not None and len(m.texturecoords) > 0 \
                        and m.texturecoords[0] is not None and len(m.texturecoords[0]) == n_verts:
                    uvs_m    = np.array(m.texturecoords[0], dtype=np.float64)[:, :2]
                    has_uvs  = True
                else:
                    uvs_m = np.zeros((n_verts, 2), dtype=np.float64)

                # Texture IDs for this submesh's material (-1 = none)
                tex_id_m      = path_to_id.get(_texture_path(props, _COLOUR_MAPS), -1)
                emis_tex_id_m = path_to_id.get(_texture_path(props, _GLOW_MAPS), -1)

                # If an emission texture exists but the constant emissive is zero, promote to
                # (1,1,1) so the kernel multiplication gives: 1 * texture = texture.
                if emis_tex_id_m >= 0 and emission.max() == 0.0:
                    emission = np.ones(3, dtype=np.float32)

                # Vertex colours: use per-face average when available and material has no real colour
                raw_faces = np.array(m.faces, dtype=np.int32)
                if (m.colors is not None and len(m.colors) > 0
                        and m.colors[0] is not None and len(m.colors[0]) == n_verts):
                    vc = np.array(m.colors[0], dtype=np.float32)[:, :3]
                    face_col = (vc[raw_faces[:, 0]] + vc[raw_faces[:, 1]] + vc[raw_faces[:, 2]]) / 3.0
                else:
                    face_col = np.tile(colour, (n_faces, 1)).astype(np.float32)

                all_verts.append(verts)
                all_faces.append(faces_m)
                all_norms.append(norms)
                all_uvs.append(uvs_m)
                all_colours.append(face_col)
                all_roughness.append(     np.full(n_faces, roughness,     dtype=np.float32))
                all_metalness.append(     np.full(n_faces, metalness,     dtype=np.float32))
                all_transmission.append(  np.full(n_faces, transmission,  dtype=np.float32))
                all_emission.append(      np.tile(emission, (n_faces, 1)).astype(np.float32))
                all_tex_ids.append(       np.full(n_faces, tex_id_m,      dtype=np.int32))
                all_emis_tex_ids.append(  np.full(n_faces, emis_tex_id_m, dtype=np.int32))
                vert_offset += n_verts

        vertices = np.concatenate(all_verts, axis=0) * scale + translate
        faces    = np.concatenate(all_faces, axis=0)
        normals  = np.concatenate(all_norms, axis=0)
        uvs      = np.concatenate(all_uvs,   axis=0) if has_uvs else None

        lens = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = normals / np.where(lens > 0, lens, 1.0)

        normal_faces = faces.copy()  # assimp gives per-vertex normals; UV faces are same

        e1 = vertices[faces[:, 1]] - vertices[faces[:, 0]]
        e2 = vertices[faces[:, 2]] - vertices[faces[:, 0]]
        crosses = np.cross(e1, e2)
        lens = np.linalg.norm(crosses, axis=1, keepdims=True)
        face_normals = crosses / np.where(lens > 1e-12, lens, 1.0)

        face_mats = {
            'colour':       np.concatenate(all_colours,      axis=0).astype(np.float64),
            'roughness':    np.concatenate(all_roughness,    axis=0),
            'metalness':    np.concatenate(all_metalness,    axis=0),
            'transmission': np.concatenate(all_transmission, axis=0),
            'emission':     np.concatenate(all_emission,     axis=0),
            'tex_id':       np.concatenate(all_tex_ids,      axis=0),
            'emis_tex_id':  np.concatenate(all_emis_tex_ids, axis=0),
        }

        # uv_faces == faces: assimp gives per-vertex UVs after JoinIdenticalVertices
        uv_faces = faces.copy() if has_uvs else None

        return vertices, faces, face_normals.astype(np.float64), normals, normal_faces, face_mats, uvs, uv_faces, tex_paths, tex_preloaded

    @staticmethod
    def _load_obj(filepath, scale, translate):
        print(f"[Mesh] Reading {filepath}...")
        with open(filepath) as fh:
            lines = fh.readlines()

        # ── Vertices ─────────────────────────────────────────────────────────
        print(f"[Mesh] Parsing vertices...")
        v_data = ' '.join(l[2:] for l in lines if len(l) > 2 and l[0] == 'v' and l[1] == ' ')
        vertices = np.fromstring(v_data, sep=' ', dtype=np.float64).reshape(-1, 3)
        vertices = vertices * scale + translate

        # ── UV coordinates ───────────────────────────────────────────────────
        vt_lines = [l for l in lines if len(l) > 3 and l[:2] == 'vt']
        if vt_lines:
            vt_data = ' '.join(l[3:] for l in vt_lines)
            uvs = np.fromstring(vt_data, sep=' ', dtype=np.float64).reshape(len(vt_lines), -1)[:, :2]
        else:
            uvs = None

        # ── Vertex normals ───────────────────────────────────────────────────
        vn_lines = [l for l in lines if len(l) > 3 and l[:2] == 'vn']
        if vn_lines:
            vn_data = ' '.join(l[3:] for l in vn_lines)
            normals = np.fromstring(vn_data, sep=' ', dtype=np.float64).reshape(-1, 3)
            norms = np.linalg.norm(normals, axis=1, keepdims=True)
            normals = normals / np.where(norms > 0, norms, 1.0)
        else:
            normals = None

        # ── Faces ────────────────────────────────────────────────────────────
        print(f"[Mesh] Parsing faces...")
        faces, normal_faces, uv_faces = Mesh._parse_faces(lines)

        # ── Face normals ─────────────────────────────────────────────────────
        e1 = vertices[faces[:, 1]] - vertices[faces[:, 0]]
        e2 = vertices[faces[:, 2]] - vertices[faces[:, 0]]
        crosses = np.cross(e1, e2)
        norms = np.linalg.norm(crosses, axis=1, keepdims=True)
        face_normals = crosses / np.where(norms > 1e-12, norms, 1.0)

        # ── MTL texture paths ────────────────────────────────────────────────
        tex_paths = []
        for l in lines:
            if l.startswith('mtllib') and len(l.split()) > 1:
                mat_tex = Mesh._parse_mtl(filepath, l.split(None, 1)[1])
                tex_paths = list(dict.fromkeys(mat_tex.values()))
                break

        return vertices, faces, face_normals.astype(np.float64), normals, normal_faces, uvs, uv_faces, tex_paths