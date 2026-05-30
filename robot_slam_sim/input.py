"""Keyboard input handling for the simulator."""

import threading

from pynput import keyboard


class GlobalKeyState:
    """Thread-safe key state captured by pynput callbacks."""

    def __init__(self, echo_events: bool = True):
        self.lock = threading.Lock()
        self.down = set()
        self.quit_requested = False
        self.camera_toggle_requested = False
        self.echo_events = echo_events

    @staticmethod
    def normalize(key):
        try:
            if hasattr(key, "char") and key.char is not None:
                return key.char.lower()
        except Exception:
            pass

        if key == keyboard.Key.esc:
            return "esc"
        return None

    def _print_press(self, key):
        if not self.echo_events:
            return
        try:
            print("PRESS:", key.char)
        except AttributeError:
            print("PRESS:", key)

    def _print_release(self, key):
        if not self.echo_events:
            return
        try:
            print("RELEASE:", key.char)
        except AttributeError:
            print("RELEASE:", key)

    def on_press(self, key):
        self._print_press(key)
        k = self.normalize(key)
        if k is None:
            return

        with self.lock:
            first_press = k not in self.down
            self.down.add(k)

            if k in ("q", "esc"):
                self.quit_requested = True

            if k == "c" and first_press:
                self.camera_toggle_requested = True

    def on_release(self, key):
        self._print_release(key)
        k = self.normalize(key)
        if k is None:
            return

        with self.lock:
            self.down.discard(k)

    def snapshot(self):
        with self.lock:
            return {
                "down": set(self.down),
                "quit_requested": self.quit_requested,
                "camera_toggle_requested": self.camera_toggle_requested,
            }

    def consume_camera_toggle(self):
        with self.lock:
            flag = self.camera_toggle_requested
            self.camera_toggle_requested = False
            return flag


def movement_from_keys(keys: set[str]):
    forward = ("w" in keys) or ("i" in keys)
    backward = ("s" in keys) or ("k" in keys)
    left = ("a" in keys) or ("j" in keys)
    right = ("d" in keys) or ("l" in keys)

    active_keys = []
    if forward:
        active_keys.append("FWD")
    if backward:
        active_keys.append("BACK")
    if left:
        active_keys.append("LEFT")
    if right:
        active_keys.append("RIGHT")

    return forward, backward, left, right, active_keys

