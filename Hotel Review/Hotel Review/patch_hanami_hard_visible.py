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
        self.pip = None
        self.cursors = [
            Entity(model="sphere", color=color.azure, scale=0.18, visible=False),
            Entity(model="sphere", color=color.yellow, scale=0.18, visible=False),
        ]
        self.preview_cube = Entity(model="cube", color=color.rgba(0, 255, 255, 130), scale=0.5, transparent=True, visible=False)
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
        self.blocks.spawn((0.0, 0.0, 1.5))
        self.blocks.spawn((0.5, 0.0, 1.5))
        self.blocks.spawn((0.0, 0.5, 1.5))
        self.blocks.rebuild_connectors()

    def _setup_scene(self) -> None:
        window.title = "Hanami - Cube Builder"
        window.borderless = False
        window.exit_button.visible = False
        window.color = color.black
        window.size = (1280, 720)

        camera.position = (0, 2.4, -6.8)
        camera.look_at(Vec3(0, 0.1, 1.5))

        AmbientLight(color=color.rgba(180, 190, 210, 255))
        key_light = DirectionalLight()
        key_light.look_at(Vec3(-1, -2, 2))

        # Hard-visible dark world backdrop and floor so the app never appears as a white screen.
        Entity(model="cube", position=(0, 1.0, 4.2), scale=(10, 6, 0.08), color=color.rgb(8, 12, 18))
        Entity(model="cube", position=(0, -1.05, 1.5), scale=(9, 0.05, 7), color=color.rgb(18, 26, 36))
        self._make_floor_grid()

        # A small 2D backing strip makes status text readable on any display background.
        Entity(parent=camera.ui, model="quad", position=(-0.42, 0.45, 0.1), scale=(0.9, 0.09), color=color.rgba(0, 0, 0, 170), transparent=True)
        Entity(parent=camera.ui, model="quad", position=(-0.35, -0.46, 0.1), scale=(1.05, 0.08), color=color.rgba(0, 0, 0, 150), transparent=True)
        self.status_text = Text("", parent=camera.ui, position=(-0.86, 0.45), scale=0.72, color=color.white)
        self.legend_text = Text(
            "Move hand: aim | Pinch: build/drag/drop | Fist: delete | Two hands: scale/rotate | P: camera | Esc: quit",
            parent=camera.ui,
            position=(-0.86, -0.46),
            scale=0.62,
            color=color.white,
        )

    def _make_floor_grid(self) -> None:
        grid_color = color.rgba(0, 190, 255, 145)
        for i in range(-8, 9):
            Entity(model="cube", position=(i * 0.5, -1.0, 1.5), scale=(0.018, 0.018, 7.0), color=grid_color, transparent=True)
        for j in range(-7, 8):
            Entity(model="cube", position=(0, -0.99, 1.5 + j * 0.5), scale=(8.0, 0.018, 0.018), color=grid_color, transparent=True)

    def input(self, key) -> None:
        if key in ("escape", "q"):
            application.quit()
        elif key == "p":
            if self.pip is None:
                self.pip = PipView(self.frame_buffer)
            else:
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
                self.cursors[slot].scale = 0.18 + pinch * 0.12
                self.cursors[slot].color = color.lime if pinch >= PINCH_ON else color.azure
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
        self.preview_cube.color = color.rgba(80, 255, 160, 155) if hand["pinch_strength"] >= PINCH_ON else color.rgba(0, 210, 255, 115)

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
        if self.pip is not None:
            self.pip.update()

        if self.show_status:
            pinch = hand_info[0][1]["pinch_strength"] if hand_info else 0.0
            self.status_text.text = (
                f"hands: {snapshot['detection_status']} | pinch: {pinch:.2f} | "
                f"tracking: {snapshot['fps_hand_tracking']:.1f} fps | "
                f"render: {(1 / dt if dt > 0 else 0):.1f} fps | cubes: {self.blocks.count()}"
            )
'''

BLOCKS = '''"""Bright wireframe-style cube system for Hanami."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from ursina import Entity, Vec3, color, destroy

from .config import BLOCK_SIZE, GRID_SIZE
from .mapping import face_adjacent, grid_snap


@dataclass
class BlockRecord:
    id: int
    position: Tuple[float, float, float]
    color_name: str = "glass"
    shape: str = "cube"


GLASS_COLORS = [
    color.rgba(0, 210, 255, 120),
    color.rgba(60, 255, 175, 120),
    color.rgba(255, 225, 70, 115),
    color.rgba(170, 130, 255, 120),
]
EDGE_COLOR = color.white


class BlockSystem:
    def __init__(self) -> None:
        self.root = Entity(name="structure_root")
        self.records: Dict[int, BlockRecord] = {}
        self.entities: Dict[int, Entity] = {}
        self.edges: Dict[int, list[Entity]] = {}
        self.connectors: list[Entity] = []
        self._ids = itertools.count(1)

    def spawn(self, position: Tuple[float, float, float]) -> int:
        block_id = next(self._ids)
        tint = GLASS_COLORS[block_id % len(GLASS_COLORS)]
        entity = Entity(parent=self.root, model="cube", color=tint, scale=BLOCK_SIZE, position=Vec3(*position), transparent=True)
        self.records[block_id] = BlockRecord(block_id, tuple(position))
        self.entities[block_id] = entity
        self.edges[block_id] = self._create_edges(entity)
        return block_id

    def _create_edges(self, block_entity: Entity) -> list[Entity]:
        half = BLOCK_SIZE / 2
        thickness = 0.03
        specs = []
        for y in (-half, half):
            for z in (-half, half):
                specs.append(((0, y, z), (BLOCK_SIZE, thickness, thickness)))
            for x in (-half, half):
                specs.append(((x, y, 0), (thickness, thickness, BLOCK_SIZE)))
        for x in (-half, half):
            for z in (-half, half):
                specs.append(((x, 0, z), (thickness, BLOCK_SIZE, thickness)))
        return [
            Entity(parent=block_entity, model="cube", position=pos, scale=scale, color=EDGE_COLOR)
            for pos, scale in specs
        ]

    def set_position(self, block_id: int, position: Tuple[float, float, float]) -> None:
        entity = self.entities.get(block_id)
        if entity:
            entity.position = Vec3(*position)
            self.records[block_id].position = tuple(position)

    def drop_snap(self, block_id: int) -> None:
        entity = self.entities.get(block_id)
        if not entity:
            return
        self.set_position(block_id, grid_snap(entity.position))
        self.rebuild_connectors()

    def nearest_block(self, position: Tuple[float, float, float], radius: float = 0.75) -> Optional[int]:
        px, py, pz = position
        best_id = None
        best_dist = radius
        for block_id, record in self.records.items():
            bx, by, bz = record.position
            dist = math.sqrt((px - bx) ** 2 + (py - by) ** 2 + (pz - bz) ** 2)
            if dist < best_dist:
                best_dist = dist
                best_id = block_id
        return best_id

    def delete(self, block_id: int) -> None:
        for edge in self.edges.pop(block_id, []):
            destroy(edge)
        entity = self.entities.pop(block_id, None)
        self.records.pop(block_id, None)
        if entity:
            destroy(entity)
        self.rebuild_connectors()

    def rebuild_connectors(self) -> None:
        for connector in self.connectors:
            destroy(connector)
        self.connectors.clear()
        items = list(self.records.items())
        for i in range(len(items)):
            id_a, rec_a = items[i]
            for id_b, rec_b in items[i + 1:]:
                if face_adjacent(rec_a.position, rec_b.position, GRID_SIZE):
                    self._add_connector(id_a, id_b)

    def _add_connector(self, id_a: int, id_b: int) -> None:
        a = self.entities[id_a].position
        b = self.entities[id_b].position
        mid = (a + b) / 2
        diff = b - a
        scale = Vec3(0.06, 0.06, 0.06)
        if abs(diff.x) > 0:
            scale.x = abs(diff.x)
        elif abs(diff.y) > 0:
            scale.y = abs(diff.y)
        else:
            scale.z = abs(diff.z)
        self.connectors.append(Entity(parent=self.root, model="cube", color=color.cyan, position=mid, scale=scale))

    def scale_structure(self, factor: float) -> None:
        self.root.scale *= max(0.92, min(1.08, factor))

    def rotate_structure(self, degrees: float) -> None:
        self.root.rotation_y += max(-5.0, min(5.0, degrees))

    def count(self) -> int:
        return len(self.records)
'''

TEST = '''"""Render-only sanity test for Hanami.

Run this if the full app shows a blank/white screen. It does not use webcam or
MediaPipe. You should see a dark scene with three bright wire cubes.
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC))

from ursina import AmbientLight, DirectionalLight, Entity, Ursina, Vec3, camera, color, window

from hanami.blocks import BlockSystem


app = Ursina()
window.title = "Hanami Render Test"
window.color = color.black
window.size = (1280, 720)
camera.position = (0, 2.4, -6.8)
camera.look_at(Vec3(0, 0.1, 1.5))
AmbientLight(color=color.rgba(180, 190, 210, 255))
light = DirectionalLight()
light.look_at(Vec3(-1, -2, 2))
Entity(model="cube", position=(0, 1.0, 4.2), scale=(10, 6, 0.08), color=color.rgb(8, 12, 18))
Entity(model="cube", position=(0, -1.05, 1.5), scale=(9, 0.05, 7), color=color.rgb(18, 26, 36))
blocks = BlockSystem()
blocks.spawn((0, 0, 1.5))
blocks.spawn((0.5, 0, 1.5))
blocks.spawn((0, 0.5, 1.5))
blocks.rebuild_connectors()
app.run()
'''


def main() -> None:
    (ROOT / "src" / "hanami" / "app.py").write_text(APP, encoding="utf-8")
    (ROOT / "src" / "hanami" / "blocks.py").write_text(BLOCKS, encoding="utf-8")
    (ROOT / "scripts" / "render_test.py").write_text(TEST, encoding="utf-8")
    print("Patched Hanami hard-visible scene and added scripts/render_test.py")


if __name__ == "__main__":
    main()
