import argparse
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pygame


matplotlib.use("Agg")


WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 640
PANEL_WIDTH = 640
PANEL_HEIGHT = 640

GRID_SIZE = 8
CELL_SIZE = 70
PANEL_PADDING = 8
GRID_PIXEL_SIZE = GRID_SIZE * CELL_SIZE
GRID_OFFSET_X = (PANEL_WIDTH - GRID_PIXEL_SIZE) // 2
GRID_OFFSET_Y = (PANEL_HEIGHT - GRID_PIXEL_SIZE) // 2

FPS = 60
MODE_1_STEPS_PER_SECOND = 8.0
MODE_2_STEPS_PER_SECOND = 240.0
MODE_3_STEPS_PER_SECOND = 520.0

COLOR_BG = (245, 244, 239)
COLOR_PANEL_DIVIDER = (35, 35, 35)
COLOR_CELL_EMPTY = (232, 230, 223)
COLOR_OBSTACLE = (44, 44, 42)
COLOR_GRID_LINE = (190, 188, 182)
COLOR_START = (76, 175, 80)
COLOR_PACKAGE = (232, 153, 52)
COLOR_GOAL = (230, 95, 85)
COLOR_AGENT = (55, 105, 219)
COLOR_OVERLAY_BG = (0, 0, 0, 140)
COLOR_TEXT_LIGHT = (248, 248, 248)
COLOR_TEXT_DARK = (30, 30, 30)


@dataclass
class GridConfig:
    size: int
    start: tuple[int, int]
    package: tuple[int, int]
    goal: tuple[int, int]
    obstacles: set[tuple[int, int]]


class HeatmapRenderer:
    def __init__(self, grid_size: int, obstacles: set[tuple[int, int]]) -> None:
        self.grid_size = grid_size
        self.obstacles = obstacles
        self.visits = np.zeros((grid_size, grid_size), dtype=float)

        self.figure, self.ax = plt.subplots(figsize=(6.4, 6.4), dpi=100)
        self.figure.patch.set_facecolor("#F5F4EF")

        self.cmap = plt.get_cmap("plasma").copy()
        self.cmap.set_bad(color="#1F1F1E")

        self.mask = np.zeros((grid_size, grid_size), dtype=bool)
        for zeile, spalte in obstacles:
            self.mask[zeile, spalte] = True

        masked = np.ma.array(self.visits, mask=self.mask)
        self.im = self.ax.imshow(masked, cmap=self.cmap, interpolation="nearest")
        self.ax.set_title("Heatmap der Besuche", fontsize=14)
        self.ax.set_xticks(range(grid_size))
        self.ax.set_yticks(range(grid_size))
        self.ax.set_xlabel("Spalte")
        self.ax.set_ylabel("Zeile")
        self.ax.set_xlim(-0.5, grid_size - 0.5)
        self.ax.set_ylim(grid_size - 0.5, -0.5)
        self.ax.grid(color="white", linewidth=0.6, alpha=0.5)
        self.colorbar = self.figure.colorbar(self.im, ax=self.ax, fraction=0.046, pad=0.04)
        self.colorbar.set_label("Besuche")

        self.figure.tight_layout()
        self.figure.canvas.draw()

    def reset(self) -> None:
        self.visits.fill(0)

    def add_visit(self, zeile: int, spalte: int) -> None:
        self.visits[zeile, spalte] += 1.0

    def render_to_surface(self) -> pygame.Surface:
        masked = np.ma.array(self.visits, mask=self.mask)
        self.im.set_data(masked)

        vmax = float(np.max(masked)) if np.max(masked) > 0 else 1.0
        self.im.set_clim(vmin=0.0, vmax=vmax)

        self.figure.canvas.draw()

        rgba = np.frombuffer(self.figure.canvas.buffer_rgba(), dtype=np.uint8)
        breite, hoehe = self.figure.canvas.get_width_height()
        rgba = rgba.reshape((hoehe, breite, 4))
        rgb = rgba[:, :, :3]

        surface = pygame.image.frombuffer(rgb.tobytes(), (breite, hoehe), "RGB")
        return pygame.transform.smoothscale(surface, (PANEL_WIDTH, PANEL_HEIGHT))


class Viewer:
    def __init__(self, daten: dict, start_mode: int | None = None) -> None:
        pygame.init()
        pygame.display.set_caption("RL Delivery Robot - Demo")
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        self.clock = pygame.time.Clock()

        self.font_small = pygame.font.SysFont("arial", 24)
        self.font_medium = pygame.font.SysFont("arial", 32, bold=True)
        self.font_large = pygame.font.SysFont("arial", 40, bold=True)

        self.episodes = daten["episodes"]
        config = daten["grid_config"]
        self.grid = GridConfig(
            size=config["size"],
            start=tuple(config["start"]),
            package=tuple(config["package"]),
            goal=tuple(config["goal"]),
            obstacles=set(tuple(o) for o in config["obstacles"]),
        )

        self.heatmap = HeatmapRenderer(self.grid.size, self.grid.obstacles)

        self.state = "menu"
        self.mode = 1
        self.mode1_episode_indices = [0, 49, 99]
        self.mode1_segment = 0
        self.current_episode_index = 0
        self.current_step_index = 0
        self.current_state = (self.grid.start[0], self.grid.start[1], 0)
        self.step_accumulator = 0.0
        self.freeze_prompt = ""

        self.button_specs = [
            ("progression", "Progression", pygame.Rect(20, 592, 190, 36)),
            ("schnell", "Schnell", pygame.Rect(220, 592, 170, 36)),
            ("turbo", "Turbo", pygame.Rect(400, 592, 160, 36)),
            ("neu", "Neu", pygame.Rect(1020, 592, 110, 36)),
            ("menue", "Menue", pygame.Rect(1140, 592, 120, 36)),
        ]

        if start_mode in (1, 2, 3):
            self.mode = start_mode
            self.restart_mode()

    def restart_mode(self) -> None:
        self.heatmap.reset()
        self.step_accumulator = 0.0
        self.freeze_prompt = ""

        if self.mode == 1:
            self.mode1_segment = 0
            self.current_episode_index = self.mode1_episode_indices[self.mode1_segment]
        else:
            self.current_episode_index = 0

        self.current_step_index = 0
        erste_episode = self.episodes[self.current_episode_index]
        self.current_state = tuple(erste_episode["trajectory"][0])
        self.heatmap.add_visit(self.current_state[0], self.current_state[1])
        self.state = "running"

    def switch_to_menu(self) -> None:
        self.state = "menu"
        self.heatmap.reset()
        self.current_step_index = 0
        self.current_state = (self.grid.start[0], self.grid.start[1], 0)

    def handle_events(self) -> bool:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                self.handle_mouse_click(event.pos)
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
                if event.key == pygame.K_1:
                    self.mode = 1
                    self.restart_mode()
                elif event.key == pygame.K_2:
                    self.mode = 2
                    self.restart_mode()
                elif event.key == pygame.K_3:
                    self.mode = 3
                    self.restart_mode()
                elif event.key == pygame.K_r:
                    if self.state != "menu":
                        self.restart_mode()
                elif event.key == pygame.K_SPACE:
                    if self.state == "mode1_wait_space":
                        self.mode1_segment += 1
                        if self.mode1_segment < len(self.mode1_episode_indices):
                            self.current_episode_index = self.mode1_episode_indices[self.mode1_segment]
                            self.current_step_index = 0
                            self.current_state = tuple(
                                self.episodes[self.current_episode_index]["trajectory"][0]
                            )
                            self.heatmap.reset()
                            self.heatmap.add_visit(self.current_state[0], self.current_state[1])
                            self.freeze_prompt = ""
                            self.state = "running"
                        else:
                            self.state = "finished"
        return True

    def handle_mouse_click(self, pos: tuple[int, int]) -> None:
        for button_id, _label, rect in self.button_specs:
            if rect.collidepoint(pos):
                if button_id == "progression":
                    self.mode = 1
                    self.restart_mode()
                elif button_id == "schnell":
                    self.mode = 2
                    self.restart_mode()
                elif button_id == "turbo":
                    self.mode = 3
                    self.restart_mode()
                elif button_id == "neu":
                    if self.state == "menu":
                        self.restart_mode()
                    else:
                        self.restart_mode()
                elif button_id == "menue":
                    self.switch_to_menu()
                return

    def update(self, dt: float) -> None:
        if self.state != "running":
            return

        if self.mode == 1:
            steps_per_second = MODE_1_STEPS_PER_SECOND
        elif self.mode == 2:
            steps_per_second = MODE_2_STEPS_PER_SECOND
        else:
            steps_per_second = MODE_3_STEPS_PER_SECOND
        step_interval = 1.0 / steps_per_second
        self.step_accumulator += dt

        while self.step_accumulator >= step_interval and self.state == "running":
            self.step_accumulator -= step_interval
            self.advance_one_step()

    def advance_one_step(self) -> None:
        episode = self.episodes[self.current_episode_index]
        trajectory = episode["trajectory"]

        if self.current_step_index < len(trajectory) - 1:
            self.current_step_index += 1
            self.current_state = tuple(trajectory[self.current_step_index])
            self.heatmap.add_visit(self.current_state[0], self.current_state[1])
            return

        if self.mode == 1:
            if self.mode1_segment == 0:
                self.freeze_prompt = "LEERTASTE -> weiter zu Run 50"
                self.state = "mode1_wait_space"
            elif self.mode1_segment == 1:
                self.freeze_prompt = "LEERTASTE -> weiter zu Run 100"
                self.state = "mode1_wait_space"
            else:
                self.state = "finished"
        else:
            if self.current_episode_index < len(self.episodes) - 1:
                self.current_episode_index += 1
                self.current_step_index = 0
                self.current_state = tuple(self.episodes[self.current_episode_index]["trajectory"][0])
                self.heatmap.add_visit(self.current_state[0], self.current_state[1])
            else:
                self.state = "finished"

    def draw(self) -> None:
        self.screen.fill(COLOR_BG)

        self.draw_left_panel()
        heatmap_surface = self.heatmap.render_to_surface()
        self.screen.blit(heatmap_surface, (PANEL_WIDTH, 0))

        pygame.draw.line(self.screen, COLOR_PANEL_DIVIDER, (PANEL_WIDTH, 0), (PANEL_WIDTH, PANEL_HEIGHT), 2)

        if self.state == "menu":
            self.draw_menu_overlay()
        elif self.state == "mode1_wait_space":
            self.draw_freeze_prompt()

        self.draw_control_buttons()

        pygame.display.flip()

    def draw_left_panel(self) -> None:
        panel_surface = pygame.Surface((PANEL_WIDTH, PANEL_HEIGHT), pygame.SRCALPHA)
        panel_surface.fill((248, 247, 242, 255))

        self.draw_grid(panel_surface)
        self.draw_markers(panel_surface)
        self.draw_agent(panel_surface)

        if self.state != "menu":
            self.draw_left_overlay(panel_surface)

        self.screen.blit(panel_surface, (0, 0))

    def grid_to_pixel(self, zeile: int, spalte: int) -> tuple[int, int]:
        x = GRID_OFFSET_X + spalte * CELL_SIZE
        y = GRID_OFFSET_Y + zeile * CELL_SIZE
        return x, y

    def draw_grid(self, panel_surface: pygame.Surface) -> None:
        for zeile in range(self.grid.size):
            for spalte in range(self.grid.size):
                x, y = self.grid_to_pixel(zeile, spalte)
                rect = pygame.Rect(x, y, CELL_SIZE, CELL_SIZE)
                if (zeile, spalte) in self.grid.obstacles:
                    color = COLOR_OBSTACLE
                else:
                    color = COLOR_CELL_EMPTY
                pygame.draw.rect(panel_surface, color, rect)
                pygame.draw.rect(panel_surface, COLOR_GRID_LINE, rect, 1)

    def draw_marker_circle(self, panel_surface: pygame.Surface, pos: tuple[int, int], color: tuple[int, int, int], text: str) -> None:
        zeile, spalte = pos
        x, y = self.grid_to_pixel(zeile, spalte)
        center = (x + CELL_SIZE // 2, y + CELL_SIZE // 2)
        radius = CELL_SIZE // 3
        pygame.draw.circle(panel_surface, color, center, radius)
        label = self.font_medium.render(text, True, COLOR_TEXT_LIGHT)
        label_rect = label.get_rect(center=center)
        panel_surface.blit(label, label_rect)

    def draw_markers(self, panel_surface: pygame.Surface) -> None:
        self.draw_marker_circle(panel_surface, self.grid.start, COLOR_START, "S")
        self.draw_marker_circle(panel_surface, self.grid.goal, COLOR_GOAL, "Z")

        paket_geholt = self.current_state[2] == 1
        if not paket_geholt:
            self.draw_marker_circle(panel_surface, self.grid.package, COLOR_PACKAGE, "P")

    def draw_agent(self, panel_surface: pygame.Surface) -> None:
        zeile, spalte, hat_paket = self.current_state
        x, y = self.grid_to_pixel(zeile, spalte)
        center = (x + CELL_SIZE // 2, y + CELL_SIZE // 2)
        radius = CELL_SIZE // 4
        pygame.draw.circle(panel_surface, COLOR_AGENT, center, radius)

        if hat_paket == 1:
            paket_size = 14
            paket_rect = pygame.Rect(
                center[0] - paket_size // 2,
                center[1] - radius - paket_size,
                paket_size,
                paket_size,
            )
            pygame.draw.rect(panel_surface, COLOR_PACKAGE, paket_rect)

    def draw_left_overlay(self, panel_surface: pygame.Surface) -> None:
        overlay_rect = pygame.Rect(PANEL_PADDING, PANEL_PADDING, PANEL_WIDTH - 2 * PANEL_PADDING, 44)
        overlay = pygame.Surface((overlay_rect.width, overlay_rect.height), pygame.SRCALPHA)
        overlay.fill(COLOR_OVERLAY_BG)
        panel_surface.blit(overlay, (overlay_rect.x, overlay_rect.y))

        paket_text = "ja" if self.current_state[2] == 1 else "nein"
        if self.mode in (2, 3):
            ep_text = f"Episode {self.current_episode_index + 1} / 100"
        else:
            ep_text = f"Episode {self.current_episode_index + 1}"

        text = f"{ep_text}   Schritt {self.current_step_index}   Paket geholt: {paket_text}"
        text_surface = self.font_small.render(text, True, COLOR_TEXT_LIGHT)
        panel_surface.blit(text_surface, (overlay_rect.x + 12, overlay_rect.y + 10))

    def draw_menu_overlay(self) -> None:
        text = "1 = Progression   2 = Schnelldurchlauf   3 = Turbo"
        surface = self.font_large.render(text, True, COLOR_TEXT_DARK)
        rect = surface.get_rect(center=(WINDOW_WIDTH // 2, WINDOW_HEIGHT // 2))

        bg_rect = rect.inflate(36, 24)
        overlay = pygame.Surface((bg_rect.width, bg_rect.height), pygame.SRCALPHA)
        overlay.fill((255, 255, 255, 230))
        self.screen.blit(overlay, (bg_rect.x, bg_rect.y))
        self.screen.blit(surface, rect)

    def draw_freeze_prompt(self) -> None:
        surface = self.font_medium.render(self.freeze_prompt, True, COLOR_TEXT_LIGHT)
        rect = surface.get_rect(center=(PANEL_WIDTH // 2, PANEL_HEIGHT - 32))

        bg_rect = rect.inflate(20, 12)
        overlay = pygame.Surface((bg_rect.width, bg_rect.height), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 150))
        self.screen.blit(overlay, (bg_rect.x, bg_rect.y))
        self.screen.blit(surface, rect)

    def draw_control_buttons(self) -> None:
        for button_id, label, rect in self.button_specs:
            if button_id in ("progression", "schnell", "turbo"):
                if (button_id == "progression" and self.mode == 1) or (button_id == "schnell" and self.mode == 2) or (button_id == "turbo" and self.mode == 3):
                    fill = (220, 240, 255)
                else:
                    fill = (255, 255, 255)
            else:
                fill = (245, 245, 245)

            pygame.draw.rect(self.screen, fill, rect, border_radius=6)
            pygame.draw.rect(self.screen, (70, 70, 70), rect, width=2, border_radius=6)
            text_surface = self.font_small.render(label, True, (20, 20, 20))
            text_rect = text_surface.get_rect(center=rect.center)
            self.screen.blit(text_surface, text_rect)

    def run(self) -> None:
        aktiv = True
        while aktiv:
            dt = self.clock.tick(FPS) / 1000.0
            aktiv = self.handle_events()
            self.update(dt)
            self.draw()
        pygame.quit()


def lade_daten(dateipfad: Path) -> dict:
    if not dateipfad.exists():
        print("Fehler: episodes.pkl wurde nicht gefunden.")
        print("Bitte zuerst 'python train.py' ausfuehren und danach 'python viewer.py' starten.")
        raise SystemExit(1)

    with dateipfad.open("rb") as f:
        return pickle.load(f)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RL Delivery Robot Viewer")
    parser.add_argument(
        "--start-mode",
        choices=["progression", "schnell", "turbo"],
        default=None,
        help="Startet den Viewer direkt in einem Modus.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dateipfad = Path(__file__).with_name("episodes.pkl")
    daten = lade_daten(dateipfad)

    mode_map = {
        None: None,
        "progression": 1,
        "schnell": 2,
        "turbo": 3,
    }
    viewer = Viewer(daten, start_mode=mode_map[args.start_mode])
    viewer.run()


if __name__ == "__main__":
    main()