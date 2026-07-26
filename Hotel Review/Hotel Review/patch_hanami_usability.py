from pathlib import Path

ROOT = Path(r"D:\Portfolio Project\Computer vision\Hanami")

APP = '''"""Ursina scene and gesture-driven cube-builder app controller."""

from __future__ import annotations

import math
import time
from typing import Optional

from ursina import (
    AmbientLight,
    DirectionalLight,
    Entity,
    Text,
    Vec3,
    application,
    camera,
    color,
    time as ursina_time,
    window,
)

from .blocks import BlockSystem
from .config import DELETE_HOLD_SECONDS, HAND_SPEED_SCALE, PINCH_OFF, PINCH_ON
from .mapping import grid_snap, hand_to_world
from .pip_view import PipView


class HanamiController(Entity):
    def __init__(self, shared_state, frame_buffer) -> None:
        super().__init__()
        self.shared_state = shared_state
        self.frame_buffer = frame_buffer
        self.blocks = BlockSystem()
        self.pip = PipView(frame_buffer)
        self.pip.toggle()  # Hidden by default. Press P if you want camera view.
        self.cursors = [
            Entity(model="sphere", color=color.rgba(90, 225, 255, 245), scale=0.16, visible=False),
            Entity(model="sphere", color=color.rgba(255, 225, 95, 245), scale=0.16, visible=False),
        ]
        self.preview_cube = Entity(
            model="cube",
            color=color.rgba(90, 225, 255, 85),
            scale=0.5,
            transparent=True,
            visible=False,
        )
        self.active_block_id: Optional[int] = None
        self.pinching = False
        self.delete_target: Optional[int] = None
        self.delete_timer = 0.0
        self.previous_two_hand_distance: Optional[float] = None
        self.previous_two_hand_angle: Optional[float] = None
        self.show_status = True
        self.legend_visible = True
        self.legend_last_shown = time.perf_counter()
        self._setup_scene()
        self.blocks.spawn((0.0, 0.0, 1.5))  # Starter cube so the scene is never empty.

    def _setup_scene(self) -> None:
        window.title = "Hanami - Gesture Cube Builder"
        window.borderless = False
        window.exit_button.visible = False
        window.color = color.rgb(10, 13, 18)
        window.size = (1280, 720)

        camera.position = (0, 2.7, -7.2)
        camera.rotation_x = 18

        AmbientLight(color=color.rgba(120, 130, 150, 255))
        key_light = DirectionalLight()
        key_light.look_at(Vec3(-1.5, -2.5, 2.0))

        Entity(model="plane", scale=(9, 1, 7), position=(0, -1.05, 1.6), color=color.rgba(26, 32, 42, 220))
        self._make_floor_grid()

        self.status_text = Text("", parent=camera.ui, position=(-0.86, 0.45), scale=0.72, color=color.rgba(225, 240, 255, 235))
        self.legend_text = Text(
            "Move hand: aim   Pinch: build/drag/drop   Fist: delete   Two hands: scale + rotate   P: camera   H/F: UI",
            parent=camera.ui,
            position=(-0.86, -0.46),
            scale=0.62,
            color=color.rgba(225, 240, 255, 205),
        )

    def _make_floor_grid(self) -> None:
        grid_color = color.rgba(115, 180, 220, 70)
        for i in range(-8, 9):
            Entity(model="cube", position=(i * 0.5, -1.035, 1.6), scale=(0.012, 0.012, 7.0), color=grid_color, transparent=True)
        for j in range(-7, 8):
            Entity(model="cube", position=(0, -1.03, 1.6 + j * 0.5), scale=(8.0, 0.012, 0.012), color=grid_color, transparent=True)

    def input(self, key) -> None:
        if key in ("escape", "q"):
            application.quit()
        elif key == "p":
            self.pip.toggle()
        elif key == "h":
            self.legend_visible = not self.legend_visible
            self.legend_text.visible = self.legend_visible
            self.legend_last_shown = time.perf_counter()
        elif key == "f":
            self.show_status = not self.show_status
            self.status_text.visible = self.show_status

    def _world_hand_positions(self, snapshot):
        out = []
        for slot, hand in enumerate(snapshot["hands"]):
            if hand["present"] and hand["landmarks"]:
                index_tip = hand["landmarks"][8]
                world = Vec3(*hand_to_world(index_tip, hand["hand_size"]))
                pinch = hand["pinch_strength"]
                self.cursors[slot].visible = True
                self.cursors[slot].position = world
                self.cursors[slot].scale = 0.16 + pinch * 0.11
                self.cursors[slot].color = color.rgba(110, 255, 190, 245) if pinch >= PINCH_ON else color.rgba(90, 225, 255, 245)
                speed = Vec3(*hand["velocity"]).length() * HAND_SPEED_SCALE
                out.append((slot, hand, world, speed))
            else:
                self.cursors[slot].visible = False
        return out

    def _update_preview(self, hand_info) -> None:
        if not hand_info or self.pinching:
            self.preview_cube.visible = False
            return
        _, hand, world, _ = hand_info[0]
        self.preview_cube.visible = True
        self.preview_cube.position = Vec3(*grid_snap(world))
        if hand["pinch_strength"] >= PINCH_ON:
            self.preview_cube.color = color.rgba(120, 255, 190, 125)
        else:
            self.preview_cube.color = color.rgba(90, 225, 255, 85)

    def _handle_primary_hand(self, hand_info, dt: float) -> None:
        self._update_preview(hand_info)

        if not hand_info:
            if self.pinching and self.active_block_id is not None:
                self.blocks.drop_snap(self.active_block_id)
            self.pinching = False
            self.active_block_id = None
            return

        _, hand, world, _ = hand_info[0]
        pinch_strength = hand["pinch_strength"]

        if not self.pinching and pinch_strength >= PINCH_ON:
            self.active_block_id = self.blocks.spawn(tuple(grid_snap(world)))
            self.pinching = True
            self.preview_cube.visible = False
            self.legend_last_shown = time.perf_counter()
            self.legend_text.visible = True
        elif self.pinching and pinch_strength <= PINCH_OFF:
            if self.active_block_id is not None:
                self.blocks.drop_snap(self.active_block_id)
            self.active_block_id = None
            self.pinching = False

        if self.pinching and self.active_block_id is not None:
            self.blocks.set_position(self.active_block_id, tuple(world))

        if hand["is_fist"] and not self.pinching:
            target = self.blocks.nearest_block(tuple(world), radius=1.0)
            if target == self.delete_target and target is not None:
                self.delete_timer += dt
            else:
                self.delete_target = target
                self.delete_timer = 0.0
            if self.delete_target is not None and self.delete_timer >= DELETE_HOLD_SECONDS:
                self.blocks.delete(self.delete_target)
                self.delete_target = None
                self.delete_timer = 0.0
        else:
            self.delete_target = None
            self.delete_timer = 0.0

    def _handle_two_hand_gestures(self, hand_info) -> None:
        if len(hand_info) < 2:
            self.previous_two_hand_distance = None
            self.previous_two_hand_angle = None
            return

        a = hand_info[0][2]
        b = hand_info[1][2]
        delta = b - a
        distance = max(delta.length(), 0.001)
        angle = math.degrees(math.atan2(delta.z, delta.x))

        if self.previous_two_hand_distance is not None:
            self.blocks.scale_structure(distance / self.previous_two_hand_distance)
        if self.previous_two_hand_angle is not None:
            diff = angle - self.previous_two_hand_angle
            if diff > 180:
                diff -= 360
            elif diff < -180:
                diff += 360
            self.blocks.rotate_structure(diff)

        self.previous_two_hand_distance = distance
        self.previous_two_hand_angle = angle

    def update(self) -> None:
        dt = ursina_time.dt
        snapshot = self.shared_state.snapshot()
        hand_info = self._world_hand_positions(snapshot)

        self._handle_primary_hand(hand_info, dt)
        self._handle_two_hand_gestures(hand_info)
        self.pip.update()

        if self.show_status:
            pinch = hand_info[0][1]["pinch_strength"] if hand_info else 0.0
            self.status_text.text = (
                f"hands: {snapshot['detection_status']}  |  "
                f"pinch: {pinch:.2f}  |  "
                f"tracking: {snapshot['fps_hand_tracking']:.1f} fps  |  "
                f"render: {(1 / dt if dt > 0 else 0):.1f} fps  |  "
                f"cubes: {self.blocks.count()}"
            )
        if self.legend_visible and time.perf_counter() - self.legend_last_shown > 7.0:
            self.legend_text.visible = False
'''

BLOCKS_PATH = ROOT / "src" / "hanami" / "blocks.py"
CONFIG_PATH = ROOT / "src" / "hanami" / "config.py"
APP_PATH = ROOT / "src" / "hanami" / "app.py"


def main() -> None:
    APP_PATH.write_text(APP, encoding="utf-8")

    blocks = BLOCKS_PATH.read_text(encoding="utf-8")
    blocks = blocks.replace("color.rgba(80, 210, 255, 78)", "color.rgba(80, 210, 255, 125)")
    blocks = blocks.replace("color.rgba(140, 255, 210, 72)", "color.rgba(140, 255, 210, 118)")
    blocks = blocks.replace("color.rgba(255, 225, 110, 70)", "color.rgba(255, 225, 110, 115)")
    blocks = blocks.replace("color.rgba(170, 145, 255, 76)", "color.rgba(170, 145, 255, 122)")
    blocks = blocks.replace("EDGE_COLOR = color.rgba(215, 245, 255, 210)", "EDGE_COLOR = color.rgba(235, 252, 255, 245)")
    BLOCKS_PATH.write_text(blocks, encoding="utf-8")

    config = CONFIG_PATH.read_text(encoding="utf-8")
    config = config.replace("PINCH_ON = 0.75", "PINCH_ON = 0.55")
    config = config.replace("PINCH_OFF = 0.55", "PINCH_OFF = 0.32")
    config = config.replace("FIST_THRESHOLD = 0.70", "FIST_THRESHOLD = 0.78")
    CONFIG_PATH.write_text(config, encoding="utf-8")

    print("Patched Hanami usability: visible preview, stronger glass cubes, easier pinch.")


if __name__ == "__main__":
    main()
