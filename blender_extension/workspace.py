"""Task submission and cloud task list UI; all Blender access stays on main thread."""

import re
import textwrap
from queue import Empty, SimpleQueue
import time

import bpy
from bpy.app.handlers import persistent

from .snapshots import capture_source
from . import extraction_queue
from .tasks import request_tasks
from .status_stream import StatusStream

_events = SimpleQueue()
_generation = 0
_next_sync = 0.0
_stream = StatusStream()
_stream_settings = None
_stream_events = SimpleQueue()
_removed_tasks = set()

_CANCELLED_STATES = {"cancelling", "cancelled"}
_RUNNING_STATES = {"training", "pausing"}
_LEGACY_SYNC_MESSAGE = re.compile(r"Synchronized\s+\d+\s+tasks?", re.IGNORECASE)
_TASK_COMMANDS = {
    "queued": ("move_up", "move_down", "cancel"),
    "training": ("pause", "cancel"),
    "pausing": ("cancel",),
    "paused": ("resume", "cancel"),
    "failed": ("retry", "cancel"),
}


def _sync_tasks(scene, tasks):
    state = scene.neuralquad_workspace
    # A removed row must not interrupt automatic extraction of submitted work.
    extraction_queue.synchronize(scene, tasks)
    visible = {
        str(task["task_id"]): task for task in tasks
        if task.get("training_state") not in _CANCELLED_STATES
        and extraction_queue.task_key(scene, task["task_id"]) not in _removed_tasks
    }
    index = state.task_index
    entries = state.cloud_tasks
    selected = entries[index].name if 0 <= index < len(entries) else None
    if list(visible) != entries.keys():
        entries.clear()
        for task_id in visible:
            entries.add().name = task_id
        selected_index = entries.find(selected) if selected is not None else -1
        state.task_index = selected_index if selected_index >= 0 else max(0, min(index, len(entries) - 1))
    for entry, task in zip(entries, visible.values()):
        entry.source_name = str(task.get("source_name") or entry.name)
        entry.status = str(task.get("training_state", "unknown"))
        entry.error = str(task.get("training_error") or "")
        progress = task.get("training_percent")
        entry.progress = progress if isinstance(progress, (float, int)) else -1


def _remove_task(state, task_id):
    entries = state.cloud_tasks
    index = entries.find(task_id)
    if index >= 0:
        entries.remove(index)
        selected = state.task_index - int(index < state.task_index)
        state.task_index = max(0, min(selected, len(entries) - 1))


def _task_counts(state):
    running = queued = 0
    for entry in state.cloud_tasks:
        if entry.name != state.pending_cancel:
            running += entry.status in _RUNNING_STATES
            queued += entry.status == "queued"
    return running, queued


def _fetch(scene, snapshot=None, parameters=None, action=None, notify=False):
    state = scene.neuralquad_workspace
    connection = scene.neuralquad_connection
    generation = _generation
    state.busy = True
    settings = (connection.service_url, connection.token)

    def complete(payload, error):
        _events.put((generation, scene, settings, snapshot is not None, action, notify, payload, error))

    try:
        request_tasks(*settings, complete, snapshot, parameters, action)
    except RuntimeError as exc:
        complete(None, str(exc))


@persistent
def reset(_unused=None):
    global _generation, _stream_settings
    _removed_tasks.clear()
    extraction_queue.reset()
    bpy.context.window_manager.nq_extraction.jobs.clear()
    _stream.close()
    _stream_settings = None
    _generation += 1
    for scene in bpy.data.scenes:
        state = scene.neuralquad_workspace
        state.busy = False
        state.message = ""
        state.sync_error = ""
        state.upload_error = ""
        state.cloud_tasks.clear()
        state.task_index = 0
        state.pending_cancel = ""


def drain():
    global _next_sync, _stream_settings
    scene = bpy.context.scene
    if scene is not None:
        connection = scene.neuralquad_connection
        settings = (connection.service_url, connection.token)
        if settings != _stream_settings:
            _stream_settings = settings
            _stream.close()
            if settings[1].strip():
                _stream.start(*settings, _stream_events.put)
    while True:
        try:
            message = _stream_events.get_nowait()
        except Empty:
            break
        if message in {"connected", "changed"}:
            _next_sync = 0.0
    while True:
        try:
            generation, scene, settings, submitted, action, notify, payload, error = _events.get_nowait()
        except Empty:
            break
        if generation != _generation:
            continue
        try:
            state = scene.neuralquad_workspace
            connection = scene.neuralquad_connection
            state.busy = False
            if action and action[1] == "cancel":
                state.pending_cancel = ""
            if settings != (connection.service_url, connection.token):
                continue
            if error:
                if not submitted and not action and not notify:
                    state.sync_error = error
                else:
                    state.message = error
                    if submitted:
                        state.upload_error = error
            elif submitted or action:
                state.upload_error = ""
                state.message = ""
                if submitted:
                    extraction_queue.submitted(scene, payload["task_id"])
                if action and action[1] == "cancel":
                    extraction_queue.forget(scene, action[0])
                    _remove_task(state, action[0])
                _next_sync = 0.0
            else:
                _sync_tasks(scene, payload["tasks"])
                state.sync_error = ""
                if notify:
                    state.message = "Synchronized successfully"
            for window in bpy.context.window_manager.windows:
                for area in window.screen.areas:
                    if area.type == "VIEW_3D":
                        area.tag_redraw()
        except (ReferenceError, AttributeError):
            continue
    if extraction_queue.tick():
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if area.type == "VIEW_3D":
                    area.tag_redraw()
    if time.monotonic() >= _next_sync:
        _next_sync = time.monotonic() + 10.0
        for scene in bpy.data.scenes:
            if scene != bpy.context.scene and not extraction_queue.awaiting(scene):
                continue
            state = scene.neuralquad_workspace
            connection = scene.neuralquad_connection
            if state.auto_sync and not state.busy and connection.token.strip():
                _fetch(scene)
    return 0.2


def _source_object_changed(self, context):
    if self.source_object is not None and self.obj_path:
        self.obj_path = ""


def _obj_path_changed(self, context):
    if self.obj_path and self.source_object is not None:
        self.source_object = None


def _mesh_object_poll(self, obj):
    return obj.type == "MESH"


class NEURALQUAD_PG_cloud_task(bpy.types.PropertyGroup):
    source_name: bpy.props.StringProperty()
    status: bpy.props.StringProperty()
    error: bpy.props.StringProperty()
    progress: bpy.props.FloatProperty(default=-1)


class NEURALQUAD_UL_cloud_tasks(bpy.types.UIList):
    def filter_items(self, context, data, propname):
        flags = [
            self.bitflag_filter_item if entry.name != data.pending_cancel else 0
            for entry in getattr(data, propname)
        ]
        return flags, []

    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        columns = row.split(factor=0.55)
        columns.label(text=item.source_name)
        status = item.status.capitalize()
        if item.status == "training" and item.progress >= 0:
            status = f"{status} {item.progress:.1f}%"
        columns.label(text=status)
        row.operator("neuralquad.remove_task", text="", icon="X").task_id = item.name


class NEURALQUAD_PG_workspace(bpy.types.PropertyGroup):
    mesh_path: bpy.props.StringProperty(name="Source mesh", subtype="FILE_PATH")
    vec_path: bpy.props.StringProperty(name="Field .vec", subtype="FILE_PATH")
    auto_sync: bpy.props.BoolProperty(name="Auto synchronize", default=True)
    obj_path: bpy.props.StringProperty(name="OBJ source", subtype="FILE_PATH", update=_obj_path_changed)
    source_object: bpy.props.PointerProperty(name="Scene mesh", type=bpy.types.Object,
                                             poll=_mesh_object_poll, update=_source_object_changed)
    target_quad_count: bpy.props.IntProperty(
        name="target quads", description="Target number of quads for extraction",
        default=200, min=200,
    )
    training_tier: bpy.props.EnumProperty(name="Training tier", items=[
        ("fast", "Fast", ""), ("standard", "Standard", ""), ("fine", "Fine", "")
    ], default="standard")
    busy: bpy.props.BoolProperty(options={"SKIP_SAVE"})
    message: bpy.props.StringProperty(options={"SKIP_SAVE"})
    sync_error: bpy.props.StringProperty(options={"SKIP_SAVE"})
    upload_error: bpy.props.StringProperty(options={"SKIP_SAVE"})
    cloud_tasks: bpy.props.CollectionProperty(type=NEURALQUAD_PG_cloud_task, options={"SKIP_SAVE"})
    task_index: bpy.props.IntProperty(min=0, options={"SKIP_SAVE"})
    pending_cancel: bpy.props.StringProperty(options={"SKIP_SAVE"})


class NEURALQUAD_OT_tasks(bpy.types.Operator):
    bl_idname = "neuralquad.tasks"
    bl_label = "Synchronize Tasks"
    submit: bpy.props.BoolProperty(default=False)

    def execute(self, context):
        scene = context.scene
        state = scene.neuralquad_workspace
        connection = scene.neuralquad_connection
        if state.busy:
            return {"CANCELLED"}
        if not connection.token.strip():
            self.report({"ERROR"}, "Enter a cloud service token first.")
            return {"CANCELLED"}
        snapshot = None
        parameters = None
        if self.submit:
            state.upload_error = ""
            try:
                snapshot = capture_source(context, bpy.path.abspath(state.obj_path) if state.obj_path else "",
                                          state.source_object)
                parameters = {"target_quad_count": state.target_quad_count,
                              "training_tier": state.training_tier}
            except (ValueError, OSError, RuntimeError) as exc:
                self.report({"ERROR"}, str(exc))
                return {"CANCELLED"}
        state.message = "Submitting source snapshot" if self.submit else "Synchronizing tasks"
        _fetch(scene, snapshot, parameters, notify=not self.submit)
        return {"FINISHED"}


class NEURALQUAD_OT_task_action(bpy.types.Operator):
    bl_idname = "neuralquad.task_action"
    bl_label = "Change Cloud Task"
    task_id: bpy.props.StringProperty()
    command: bpy.props.EnumProperty(items=[(name, name.title(), "") for name in
        ("pause", "resume", "retry", "cancel", "move_up", "move_down")])

    def execute(self, context):
        state = context.scene.neuralquad_workspace
        if state.busy:
            return {"CANCELLED"}
        if not context.scene.neuralquad_connection.token.strip():
            self.report({"ERROR"}, "Enter a cloud service token first.")
            return {"CANCELLED"}
        if self.command == "cancel":
            state.pending_cancel = self.task_id
            state.message = ""
        _fetch(context.scene, action=(self.task_id, self.command))
        return {"FINISHED"}


class NEURALQUAD_OT_remove_task(bpy.types.Operator):
    """Remove this row for the current session without cancelling the cloud job"""

    bl_idname = "neuralquad.remove_task"
    bl_label = "Remove from queue"
    task_id: bpy.props.StringProperty()

    def execute(self, context):
        scene = context.scene
        state = scene.neuralquad_workspace
        if self.task_id not in state.cloud_tasks:
            return {"CANCELLED"}
        _removed_tasks.add(extraction_queue.task_key(scene, self.task_id))
        _remove_task(state, self.task_id)
        return {"FINISHED"}


def _lines(layout, text, width):
    for line in textwrap.wrap(text, width=max(16, width)):
        layout.label(text=line)


def _draw_cloud_queue(layout, state):
    queue = layout.box()
    running, queued = _task_counts(state)
    counts = queue.row(align=True)
    counts.label(text=f"Running: {running}")
    counts.label(text=f"Waiting: {queued}")
    queue.template_list("NEURALQUAD_UL_cloud_tasks", "", state, "cloud_tasks",
                        state, "task_index", rows=5, maxrows=5)
    if not 0 <= state.task_index < len(state.cloud_tasks):
        return
    task = state.cloud_tasks[state.task_index]
    if task.name == state.pending_cancel:
        return
    if task.error:
        _lines(queue, task.error, 46)
    row = queue.row(align=True)
    row.enabled = not state.busy
    for command in _TASK_COMMANDS.get(task.status, ()):
        operator = row.operator("neuralquad.task_action", text=command.replace("_", " ").title())
        operator.task_id = task.name
        operator.command = command


class NEURALQUAD_PT_workspace(bpy.types.Panel):
    bl_label = "Cloud NeurCross"
    bl_idname = "NEURALQUAD_PT_workspace"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "NeuralQuad"

    def draw(self, context):
        state = context.scene.neuralquad_workspace
        layout = self.layout
        source = layout.box()
        source.label(text="Select one mesh, or choose an OBJ")
        source.prop(state, "obj_path")
        source.prop(state, "source_object", text="Scene mesh")
        source.prop(state, "target_quad_count")
        layout.prop(state, "training_tier")
        layout.prop(state, "auto_sync")
        row = layout.row()
        row.enabled = not state.busy
        row.operator("neuralquad.tasks", text="Submit source").submit = True
        row.operator("neuralquad.tasks", text="Synchronize")
        if state.upload_error:
            alert = layout.box()
            alert.alert = True
            alert.label(text=state.upload_error, icon="ERROR")
        message = state.message
        # Older versions could leave a task-count status in the scene state.
        if message and message != state.upload_error and not _LEGACY_SYNC_MESSAGE.fullmatch(message.strip()):
            layout.label(text=message)
        if state.sync_error and state.sync_error != state.message:
            layout.label(text=state.sync_error, icon="ERROR")
        _draw_cloud_queue(layout, state)


CLASSES = (NEURALQUAD_PG_cloud_task, NEURALQUAD_PG_workspace, NEURALQUAD_UL_cloud_tasks,
           NEURALQUAD_OT_tasks, NEURALQUAD_OT_task_action, NEURALQUAD_OT_remove_task,
           NEURALQUAD_PT_workspace)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    extraction_queue.register()
    bpy.types.Scene.neuralquad_workspace = bpy.props.PointerProperty(type=NEURALQUAD_PG_workspace)
    bpy.app.handlers.load_pre.append(reset)
    bpy.app.timers.register(drain, first_interval=0.2, persistent=True)


def unregister():
    global _generation, _stream_settings
    _stream.close()
    _stream_settings = None
    _generation += 1
    bpy.app.handlers.load_pre.remove(reset)
    if bpy.app.timers.is_registered(drain):
        bpy.app.timers.unregister(drain)
    _removed_tasks.clear()
    extraction_queue.unregister()
    del bpy.types.Scene.neuralquad_workspace
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
