"""Blender registration and the non-blocking cloud connection panel."""

from queue import Empty, SimpleQueue

# Blender supplies bpy at runtime; this module is not imported by the CLI.
import bpy  # noqa: F401
from bpy.app.handlers import persistent

from .client import ClientResult, request_health

_results = SimpleQueue()
_generation = 0


@persistent
def _reset_connections(_unused=None):
    global _generation
    _generation += 1
    for scene in bpy.data.scenes:
        state = scene.neuralquad_connection
        state.busy = False
        state.status = "Not connected"
        state.error = ""
        state.last_status_code = 0
        state.token = ""


def _drain_results():
    while True:
        try:
            generation, scene, settings, result = _results.get_nowait()
        except Empty:
            break
        if generation != _generation:
            continue
        try:
            state = scene.neuralquad_connection
            state.busy = False
            if (state.service_url, state.token) == settings:
                _apply_result(state, result)
            else:
                state.status = "Settings changed; check connection again"
        except (ReferenceError, AttributeError):
            continue
    return 0.1


def _apply_result(state, result: ClientResult) -> None:
    """Copy a worker result into Blender state on the timer thread."""
    state.busy = False
    state.last_status_code = result.status_code or 0
    if result.ok:
        state.status = "Connected"
        state.error = ""
        return
    state.status = "Error"
    state.error = result.message or "Cloud service request failed."


def _settings_changed(self, context):
    self.status = "Not connected"
    self.error = ""
    self.last_status_code = 0


class NEURALQUAD_PG_connection(bpy.types.PropertyGroup):
    """User-editable connection settings and observable connection state."""

    service_url: bpy.props.StringProperty(
        name="Service URL",
        description="HTTP(S) address of the NeuralQuad cloud service",
        default="http://127.0.0.1:8000",
        update=_settings_changed,
    )
    token: bpy.props.StringProperty(
        name="Token",
        description="Authentication token; it is not displayed in status messages",
        options={"SKIP_SAVE"},
        update=_settings_changed,
    )
    status: bpy.props.StringProperty(name="Status", default="Not connected", options={"SKIP_SAVE"})
    error: bpy.props.StringProperty(name="Error", default="", options={"SKIP_SAVE"})
    last_status_code: bpy.props.IntProperty(name="HTTP status", default=0, options={"SKIP_SAVE"})
    busy: bpy.props.BoolProperty(name="Busy", default=False, options={"SKIP_SAVE"})


class NEURALQUAD_OT_check_connection(bpy.types.Operator):
    """Check cloud authentication without blocking Blender's UI thread."""

    bl_idname = "neuralquad.check_connection"
    bl_label = "Check Connection"
    bl_options = {"REGISTER"}

    def execute(self, context):
        state = context.scene.neuralquad_connection
        if state.busy:
            self.report({"INFO"}, "A connection check is already running.")
            return {"CANCELLED"}
        state.busy = True
        state.status = "Connecting"
        state.error = ""
        generation = _generation
        scene = context.scene
        settings = (state.service_url, state.token)
        request_health(*settings, lambda result: _results.put((generation, scene, settings, result)))
        return {"FINISHED"}


class NEURALQUAD_PT_default_panel(bpy.types.Panel):
    """Small, non-blocking panel for cloud connection preflight."""

    bl_label = "NeuralQuad"
    bl_idname = "NEURALQUAD_PT_default_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "NeuralQuad"

    def draw(self, context):
        layout = self.layout
        layout.label(text="NeuralQuad is ready")
        state = context.scene.neuralquad_connection
        layout.prop(state, "service_url")
        layout.prop(state, "token")
        row = layout.row()
        row.enabled = not state.busy
        row.operator("neuralquad.check_connection")
        layout.label(text=f"Status: {state.status}")
        if state.error:
            layout.label(text=state.error, icon="ERROR")


CLASSES = (NEURALQUAD_PG_connection, NEURALQUAD_OT_check_connection, NEURALQUAD_PT_default_panel)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.neuralquad_connection = bpy.props.PointerProperty(type=NEURALQUAD_PG_connection)
    # Blender restricts bpy.data during add-on registration. Defer scene access
    # until the first timer tick, when the full blend data is available.
    bpy.app.timers.register(_reset_connections, first_interval=0.0)
    bpy.app.handlers.load_pre.append(_reset_connections)
    bpy.app.timers.register(_drain_results, first_interval=0.1, persistent=True)


def unregister():
    global _generation
    _generation += 1
    bpy.app.handlers.load_pre.remove(_reset_connections)
    if bpy.app.timers.is_registered(_drain_results):
        bpy.app.timers.unregister(_drain_results)
    if bpy.app.timers.is_registered(_reset_connections):
        bpy.app.timers.unregister(_reset_connections)
    del bpy.types.Scene.neuralquad_connection
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
