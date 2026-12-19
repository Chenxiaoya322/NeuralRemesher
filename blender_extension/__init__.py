"""Blender entry point for the NeuralQuad client."""

from . import field_preview, panel, workspace


def register():
    panel.register()
    field_preview.register()
    workspace.register()


def unregister():
    workspace.unregister()
    field_preview.unregister()
    panel.unregister()


__all__ = ["register", "unregister"]
