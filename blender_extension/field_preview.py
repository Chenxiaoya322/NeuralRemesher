"""Preview a sampled cross field in a separate Blender scene."""

import threading
from queue import SimpleQueue, Empty

import bpy

from .artifacts import validate_pair


def prepare(mesh, field):
    vertices, faces, rows = validate_pair(mesh, field)
    extent = max(max(vertex[axis] for vertex in vertices) - min(vertex[axis] for vertex in vertices)
                 for axis in range(3))
    length = extent * 0.003
    segments = []
    step = max(1, (len(faces) + 2499) // 2500)
    for index in range(0, len(faces), step):
        center = [sum(vertices[i][axis] for i in faces[index]) / 3 for axis in range(3)]
        for offset in (0, 3):
            vector = rows[index][offset:offset+3]
            norm = sum(value * value for value in vector) ** 0.5
            segments.append(tuple(center[axis] - vector[axis] / norm * length for axis in range(3)) +
                            tuple(center[axis] + vector[axis] / norm * length for axis in range(3)))
    return (vertices, faces), segments


class NEURALQUAD_OT_field_preview(bpy.types.Operator):
    bl_idname = "neuralquad.field_preview"
    bl_label = "Preview Source and Cross Field"

    def invoke(self, context, event):
        state = context.scene.neuralquad_workspace
        mesh, field = bpy.path.abspath(state.mesh_path), bpy.path.abspath(state.vec_path)
        self._events = SimpleQueue()
        events = self._events

        def worker():
            try:
                source, segments = prepare(mesh, field)
                events.put((source, segments, ""))
            except Exception as exc:
                events.put((None, None, str(exc)))

        threading.Thread(target=worker, name="neuralquad-preview", daemon=True).start()
        self._timer = context.window_manager.event_timer_add(0.2, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type == "ESC":
            context.window_manager.event_timer_remove(self._timer)
            return {"CANCELLED"}
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        try:
            source, segments, error = self._events.get_nowait()
        except Empty:
            return {"PASS_THROUGH"}
        context.window_manager.event_timer_remove(self._timer)
        if error:
            self.report({"ERROR"}, error)
            return {"CANCELLED"}
        self._prepared = (source, segments)
        return self.execute(context)

    def execute(self, context):
        if not hasattr(self, "_prepared"):
            return self.invoke(context, None)
        scene = None
        try:
            source, segments = self._prepared
            vertices, edges = [], []
            for segment in segments:
                index = len(vertices)
                vertices.extend((segment[:3], segment[3:]))
                edges.append((index, index+1))
            scene = bpy.data.scenes.new("NeuralQuad Field Preview")
            geometry = bpy.data.meshes.new("Source preview")
            geometry.from_pydata(source[0], [], source[1])
            scene.collection.objects.link(bpy.data.objects.new(geometry.name, geometry))
            geometry = bpy.data.meshes.new("Cross field segments")
            geometry.from_pydata(vertices, edges, [])
            obj = bpy.data.objects.new(geometry.name, geometry)
            obj.show_in_front = True
            scene.collection.objects.link(obj)
            windows = {window.as_pointer() for window in context.window_manager.windows}
            bpy.ops.wm.window_new_main()
            window = next(window for window in context.window_manager.windows if window.as_pointer() not in windows)
            window.scene = scene
            for area in window.screen.areas:
                if area.type == "VIEW_3D":
                    with context.temp_override(window=window, area=area):
                        bpy.ops.view3d.view_all(center=True)
        except (OSError, ValueError, RuntimeError, StopIteration) as exc:
            if scene is not None and all(window.scene != scene for window in context.window_manager.windows):
                bpy.data.scenes.remove(scene)
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


def register():
    bpy.utils.register_class(NEURALQUAD_OT_field_preview)


def unregister():
    bpy.utils.unregister_class(NEURALQUAD_OT_field_preview)
