"""Session-local PyQuadWild queue. Only the Blender timer touches RNA."""
import atexit
import ctypes
import os
from pathlib import Path
from queue import Empty, SimpleQueue
import shutil
import signal
import subprocess
import textwrap
from uuid import uuid4

import bpy
from mathutils import Matrix

from .artifacts import download_pair
from .mesh_obj import read_obj

_pending = set()
_previews = []
_downloads = SimpleQueue()
_process = None
_active = None
_actions = {
    "running": ("Pause", "Cancel"),
    "paused": ("Resume", "Cancel"),
    "completed": ("Preview", "Import"),
    "failed": ("Retry",),
}
_removable = {"queued", "completed", "failed"}


def task_key(scene, task_id):
    connection = scene.neuralquad_connection
    return (scene.session_uid, connection.service_url, hash(connection.token), str(task_id))


def submitted(scene, task_id):
    _pending.add(task_key(scene, task_id))


def awaiting(scene):
    account = task_key(scene, "")[:3]
    return any(key[:3] == account for key in _pending)


def forget(scene, task_id):
    _pending.discard(task_key(scene, task_id))


def synchronize(scene, tasks):
    for task in tasks:
        task_id = str(task["task_id"])
        key = task_key(scene, task_id)
        if (key in _pending and task.get("training_state") == "completed"
                and task.get("artifact_state") == "available"):
            enqueue(scene, task_id, str(task.get("source_name") or task_id))
            _pending.discard(key)


def enqueue(scene, task_id="", source_name=""):
    state = scene.neuralquad_workspace
    queue = bpy.context.window_manager.nq_extraction
    if task_id:
        for index, item in enumerate(queue.jobs):
            if item.task_id == task_id and item.service == scene.neuralquad_connection.service_url:
                queue.index = index
                return
    job = queue.jobs.add()
    job.name = uuid4().hex
    job.target = state.target_quad_count
    if task_id:
        job.task_id = task_id
        job.service = scene.neuralquad_connection.service_url
        job.source = source_name
        download(scene, job)
    else:
        job.mesh = bpy.path.abspath(state.mesh_path)
        job.field = bpy.path.abspath(state.vec_path)
        job.source = Path(job.mesh).stem
    queue.index = len(queue.jobs) - 1


def directory(job):
    root = bpy.utils.user_resource("DATAFILES", path="neuralquad/extractions", create=True)
    if not root:
        raise OSError("Cannot create the NeuralQuad data directory.")
    path = Path(root) / job.name
    path.mkdir(exist_ok=True)
    return path


def download(scene, job):
    connection = scene.neuralquad_connection
    job.status = "downloading"
    uid = job.name
    metadata = {}
    try:
        if not connection.token or connection.service_url != job.service:
            raise ValueError("Reconnect to the original service before retrying.")
        download_pair(job.service, connection.token, job.task_id, directory(job) / "source.obj",
                      lambda paths, error: _downloads.put((uid, paths, metadata, error)),
                      metadata=metadata)
    except (OSError, RuntimeError, ValueError) as exc:
        job.status, job.error = "failed", str(exc)


def _command(job, output):
    configured = os.getenv("NEURALQUAD_ROOT")
    root = Path(configured).expanduser() if configured else Path(__file__).resolve().parents[1] / "Neurcross"
    if not (root / "neuralquad/extract_quad_mesh.py").is_file():
        raise ValueError("Set NEURALQUAD_ROOT to the Neurcross directory and restart Blender.")
    root = root.resolve()
    candidates = [
        os.getenv("NEURALQUAD_PYTHON"), root / ".venv/Scripts/python.exe",
        root / ".venv/bin/python",
        shutil.which("python"), shutil.which("python3"),
    ]
    python = next((str(p) for p in candidates if p and Path(p).is_file()), None)
    if not python:
        raise ValueError("Set NEURALQUAD_PYTHON to a Python executable.")
    args = [python, "-E", "-m", "neuralquad", "extract", job.mesh, job.field, str(output),
            "--target-quad-count", str(job.target), "--smooth" if job.smooth else "--no-smooth"]
    return root, args


def _pause(process, pause):
    if os.name != "nt":
        process.send_signal(signal.SIGSTOP if pause else signal.SIGCONT)
        return
    # QuadWild runs its native threads inside the Python child.
    api = ctypes.WinDLL("ntdll")
    operation = api.NtSuspendProcess if pause else api.NtResumeProcess
    if operation(ctypes.c_void_p(int(process._handle))) != 0:
        raise OSError("Could not change the extractor process state.")


def reset():
    global _process, _active
    _pending.clear()
    _previews.clear()
    if _process and _process.poll() is None:
        _process.kill()
        _process.wait()
    _process = _active = None


def _clean_previews():
    for scene, obj, mesh in _previews[:]:
        try:
            if any(w.scene == scene for w in bpy.context.window_manager.windows):
                continue
            # Keep previews the user has edited or linked into another scene.
            if len(scene.objects) == 1 and scene.objects.get(obj.name) == obj and not scene.use_fake_user:
                bpy.data.scenes.remove(scene)
                if obj.users == 0:
                    bpy.data.objects.remove(obj)
                if mesh.users == 0:
                    bpy.data.meshes.remove(mesh)
        except ReferenceError:
            pass
        _previews.remove((scene, obj, mesh))


def tick():
    if _previews:
        _clean_previews()
    global _process, _active
    queue = bpy.context.window_manager.nq_extraction
    changed = False
    while True:
        try:
            uid, paths, metadata, error = _downloads.get_nowait()
        except Empty:
            break
        job = queue.jobs.get(uid)
        if job is None:
            continue
        changed = True
        if error:
            job.status, job.error = "failed", error
        else:
            job.mesh, job.field = paths
            job.target = metadata["target"]
            job.transform = metadata["transform"]
            job.smooth = metadata["smooth"]
            job.status = "queued"
    if _process:
        code = _process.poll()
        if code is None:
            return changed
        job = queue.jobs.get(_active)
        _process = _active = None
        changed = True
        if job:
            output = Path(job.output)
            if job.status == "cancelling":
                queue.jobs.remove(queue.jobs.find(job.name))
                queue.index = min(queue.index, max(0, len(queue.jobs) - 1))
            elif code == 0 and output.is_file():
                job.status = "completed"
            else:
                job.status = "failed"
                job.error = f"Extraction failed ({code})."
                try:
                    with output.with_suffix(".log").open("rb") as log:
                        log.seek(max(0, log.seek(0, 2) - 2048))
                        job.error += " " + log.read().decode(errors="replace").strip().splitlines()[-1][:300]
                except (OSError, IndexError):
                    pass
    for job in queue.jobs:
        if job.status != "queued":
            continue
        try:
            output = directory(job) / "quads.obj"
            root, args = _command(job, output)
            job.output = str(output)
            with output.with_suffix(".log").open("wb") as log:
                _process = subprocess.Popen(args, cwd=root, stdout=log, stderr=subprocess.STDOUT,
                                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            _active = job.name
            job.status = "running"
        except (OSError, ValueError, RuntimeError) as exc:
            job.status, job.error = "failed", str(exc)
        return True
    return changed


def show_result(context, job, preview):
    vertices, faces = read_obj(job.output)
    scene = context.scene
    if preview:
        windows = set(context.window_manager.windows)
        bpy.ops.wm.window_new_main()
        window = next(w for w in context.window_manager.windows if w not in windows)
        scene = bpy.data.scenes.new("PyQuadWild Preview")
        window.scene = scene
    mesh = bpy.data.meshes.new(job.source + (" Preview" if preview else " Quads"))
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(mesh.name, mesh)
    scene.collection.objects.link(obj)
    obj.matrix_world = Matrix([job.transform[i:i+4] for i in range(0, 16, 4)])
    if preview:
        _previews.append((scene, obj, mesh))
        obj.show_wire = obj.show_all_edges = True
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                region = next(r for r in area.regions if r.type == "WINDOW")
                with context.temp_override(window=window, area=area, region=region):
                    bpy.ops.view3d.view_all(center=True)


class NQ_PG_extraction_job(bpy.types.PropertyGroup):
    source: bpy.props.StringProperty()
    task_id: bpy.props.StringProperty()
    service: bpy.props.StringProperty()
    status: bpy.props.StringProperty(default="queued")
    error: bpy.props.StringProperty()
    mesh: bpy.props.StringProperty()
    field: bpy.props.StringProperty()
    output: bpy.props.StringProperty()
    target: bpy.props.IntProperty()
    smooth: bpy.props.BoolProperty(default=True)
    transform: bpy.props.FloatVectorProperty(size=16, default=tuple(float(i % 5 == 0) for i in range(16)))


class NQ_PG_extraction(bpy.types.PropertyGroup):
    jobs: bpy.props.CollectionProperty(type=NQ_PG_extraction_job)
    index: bpy.props.IntProperty(min=0)


def button(row, command, uid="", icon="NONE", label=None):
    op = row.operator("neuralquad.extract_action", text="" if icon != "NONE" else (label or command), icon=icon)
    op.command, op.uid = command, uid


class NQ_UL_extractions(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        columns = row.split(factor=0.55)
        columns.label(text=item.source)
        columns.label(text=item.status.capitalize())
        if item.status in _removable:
            button(row, "Remove", item.name, "X")


class NEURALQUAD_OT_extract_action(bpy.types.Operator):
    bl_idname = "neuralquad.extract_action"
    bl_label = "PyQuadWild"
    command: bpy.props.StringProperty()
    uid: bpy.props.StringProperty()

    @classmethod
    def description(cls, context, properties):
        return "Remove from queue" if properties.command == "Remove" else properties.command

    def execute(self, context):
        queue = context.window_manager.nq_extraction
        cmd = self.command
        if cmd == "Extract OBJ + Field":
            enqueue(context.scene)
            return {"FINISHED"}
        job = queue.jobs.get(self.uid)
        if not job:
            return {"CANCELLED"}
        if cmd == "Remove" and job.status in _removable:
            index = queue.jobs.find(self.uid)
            selected = queue.index - int(index < queue.index)
            queue.jobs.remove(index)
            queue.index = max(0, min(selected, len(queue.jobs)-1))
            return {"FINISHED"}
        if cmd not in _actions.get(job.status, ()):
            return {"CANCELLED"}
        try:
            if cmd in ("Preview", "Import"):
                show_result(context, job, cmd == "Preview")
                if cmd == "Import":
                    bpy.ops.ed.undo_push(message="Import PyQuadWild mesh")
            elif cmd == "Retry":
                job.error = ""
                if job.task_id and not job.mesh:
                    download(context.scene, job)
                else:
                    job.status = "queued"
            elif job.name == _active and _process.poll() is None:
                if cmd == "Cancel":
                    _process.kill()
                    job.status = "cancelling"
                else:
                    _pause(_process, cmd == "Pause")
                    job.status = "paused" if cmd == "Pause" else "running"
        except (OSError, RuntimeError, ValueError, StopIteration) as exc:
            self.report({"ERROR"}, str(exc) or "Cannot open preview window.")
            return {"CANCELLED"}
        return {"FINISHED"}


class NEURALQUAD_PT_pyquadwild(bpy.types.Panel):
    bl_label = "PyQuadWild"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "NeuralQuad"

    def draw(self, context):
        queue = context.window_manager.nq_extraction
        state = context.scene.neuralquad_workspace
        field = self.layout.box()
        field.prop(state, "mesh_path")
        field.prop(state, "vec_path")
        preview = field.row()
        preview.enabled = bool(state.mesh_path and state.vec_path)
        preview.operator_context = "INVOKE_DEFAULT"
        preview.operator("neuralquad.field_preview")

        row = field.row()
        row.enabled = bool(state.mesh_path and state.vec_path)
        button(row, "Extract OBJ + Field", label="local extract")

        box = self.layout.box()
        counts = box.row(align=True)
        for status, label in (("running", "Running"), ("queued", "Waiting")):
            counts.label(text=f"{label}: {sum(j.status == status for j in queue.jobs)}")
        box.template_list("NQ_UL_extractions", "", queue, "jobs", queue, "index", rows=5, maxrows=5)
        if 0 <= queue.index < len(queue.jobs):
            job = queue.jobs[queue.index]
            row = box.row(align=True)
            for cmd in _actions.get(job.status, ()):
                button(row, cmd, job.name)
            for line in textwrap.wrap(job.error, 44):
                box.label(text=line)
            if job.output and job.status in {"failed", "completed"}:
                box.operator("wm.path_open", text="Open Folder", icon="FILE_FOLDER").filepath = str(Path(job.output).parent)


CLASSES = (NQ_PG_extraction_job, NQ_PG_extraction, NQ_UL_extractions,
           NEURALQUAD_OT_extract_action, NEURALQUAD_PT_pyquadwild)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.nq_extraction = bpy.props.PointerProperty(type=NQ_PG_extraction, options={"SKIP_SAVE"})
    atexit.register(reset)


def unregister():
    atexit.unregister(reset)
    reset()
    del bpy.types.WindowManager.nq_extraction
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
