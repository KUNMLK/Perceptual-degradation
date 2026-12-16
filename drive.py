"""Place beside bilnd_depth_lab.sh and run python drive.py. Interactive simulation only."""
from contextlib import contextmanager
from datetime import datetime
import argparse
import copy
import signal
import tempfile
import subprocess
import math
import os
from pathlib import Path
from queue import Empty, SimpleQueue
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "source/bilnd_depth_lab"))
TERRAIN, LEVEL, SEED = "course", 5, 42
MUJOCO_DIR = Path(os.getenv("UNITREE_MUJOCO_DIR", ROOT.parent / "unitree_mujoco")).expanduser()


ROLES = ("blind", "teacher", "student", "prh")
ROLE = ROLES[0]  # Overridden at startup before loading the model.


def parse_options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", type=str.lower, choices=ROLES,
                        help="Policy to run. Omit to select in the terminal.")
    parser.add_argument("--checkpoint", type=Path, help="Explicit trusted .pt or .onnx file")
    parser.add_argument("--blind", type=Path, help="Blind PPO .pt for PRH")
    parser.add_argument("--student", type=Path, help="Depth Student .pt for PRH")
    parser.add_argument("--handover", choices=("one_way", "two_way"),
                        help="PRH v3 adapter on Blind entry only or both directions")
    parser.add_argument("--handover_steps", type=int, help="PRH v3 adapter duration (default 15)")
    args = parser.parse_args()
    if args.handover_steps is not None and args.handover_steps < 1:
        parser.error("--handover_steps must be positive")
    return args


def select_role():
    print("\nG1  /  Select a policy\n"
          "  1    Blind      Proprioception only\n"
          "  2    Teacher    Proprioception + terrain heights\n"
          "  3    Student    Proprioception + depth images\n"
          "  4    PRH        Student / Blind handover\n")
    while True:
        choice = input("Policy [1/2/3/4, Enter = Blind, q = quit]: ").strip().lower() or "1"
        if choice == "q":
            raise SystemExit(0)
        if choice in ROLES:
            return choice
        if choice in ("1", "2", "3", "4"):
            return ROLES[int(choice) - 1]
        print("Choose 1, 2, 3 or 4.")


def select_checkpoint(role, explicit):
    if explicit is not None:
        path = explicit.expanduser()
        if not path.is_file():
            raise SystemExit(f"Checkpoint not found: {path}")
        return path.resolve()

    if role == "prh":
        runs = [p for folder in ("logs/prh", "logs/prh_v2", "logs/prh_v3")
                for p in (ROOT / folder).glob("*/prh_*.pt") if p.is_file()]
        if runs:
            return max(runs, key=lambda p: p.stat().st_mtime_ns).resolve()
        raise SystemExit("Train PRH first or specify --checkpoint /path/to/prh_N.pt")
    filename = "student_3000.pt" if role == "student" else "model_4999.pt"
    for project in (ROOT, ROOT.parent / "bilnd_depth_lab", ROOT.parent / "g1_rl_lab"):
        runs = project / "logs/rsl_rl" / f"g1_{role}"
        matches = [p for p in runs.glob(f"*/{filename}") if p.is_file()]
        if matches:
            return max(matches, key=lambda p: p.stat().st_mtime_ns).resolve()
        fallback = project / "checkpoints" / role / f"{role}_final.pt"
        if fallback.is_file():
            return fallback.resolve()

    print(f"No final {role} checkpoint found in this project or ../g1_rl_lab.")
    while True:
        raw = input("Enter a trusted checkpoint path (Enter to exit): ").strip()
        if not raw:
            raise SystemExit(1)
        path = Path(raw.strip("\"'")).expanduser()
        if path.is_file():
            return path.resolve()
        print(f"File not found: {path}")


class Drive:
    def __init__(self):
        self.keys = SimpleQueue()
        self.views = {'M'}
        self.auto = False
        self.selected = 1
        self.strength = {1: 75, 2: 75, 3: 20}  # percent, percent, cm
        self.handover = ""
        self.reset()

    def reset(self):
        self.speed = 0  # tenths of m/s
        self.side = self.turn = 0
        self.route = ""
        self.switches = 0
        self.paused = True
        self.end = None

    def key(self, code):
        if 32 <= code <= 126:
            self.keys.put(chr(code).upper())

    def poll(self):
        while True:
            try:
                k = self.keys.get_nowait()
            except Empty:
                return False
            if k in "012345":
                if k == "0":
                    self.views.discard("G")
                else:
                    self.selected = int(k)
                    self.views.add("G")
            elif k in "+=-" and self.selected in self.strength:
                value = self.strength[self.selected] + (-5 if k == "-" else 5)
                self.strength[self.selected] = max(0, min(100, value))
            elif k in "VBNMG":
                self.views.symmetric_difference_update({k})
            elif k == "T":
                self.auto = not self.auto
            elif k == "R":
                self.reset()
                return True
            elif self.end:
                continue
            elif k == "P":
                self.paused = not self.paused
            elif k == " ":
                self.speed = self.side = self.turn = 0
            elif k == "Z":
                self.speed = 0
            elif k == "X":
                self.side = 0
            elif k == "C":
                self.turn = 0
            elif k in "WSADQE":
                self.paused = False
                if k in "WS":
                    self.speed = max(-5, min(10, self.speed + (1 if k == "W" else -1)))
                elif k in "AD":
                    self.side = max(-3, min(3, self.side + (1 if k == "A" else -1)))
                else:
                    self.turn = max(-3, min(3, self.turn + (1 if k == "Q" else -1)))

    def command(self):
        # Integer tenths avoid residual commands after opposite key presses.
        return self.speed / 10, self.side / 10, self.turn / 10

    @property
    def fault(self):
        return self.selected if "G" in self.views else 0

    def noise_label(self):
        i = self.selected
        name = ("Clean", "Dropout", "Occlusion", "Gaussian", "Freeze", "Blackout")[i]
        if i in self.strength:
            name += f" {self.strength[i]}" + ("cm std" if i == 3 else "%")
        return name if self.fault else f"Clean (G: {name})"

    def report(self, actor, route):
        from bilnd_depth_lab.prh import STEPS
        branch = "Student" if route["visual"].item() else "Blind"
        self.switches += int(route["switched"].item())
        age = int(actor.age.item())
        cache = actor.keep if hasattr(actor, "keep") else actor.token
        token = f"{age}/{STEPS}" if age <= STEPS and cache.any().item() else "empty"
        self.route = (f"{branch} Q={route['score'].item():.3f} beta={route['beta'].item():.2f}"
                      f"  Token age {token}  Switches {self.switches}")

    def panel(self):
        state = self.end or ("PAUSED" if self.paused else "RUN")
        vx, vy, yaw = self.command()
        return (f"{state}   Auto reset: {'ON' if self.auto else 'OFF'}\n"
                f"Target vx {vx:+.1f}   vy {vy:+.1f} m/s   yaw {yaw:+.1f} rad/s\n"
                "W/S forward   A/D side   Q/E yaw rate   Space stop\n"
                "Z/X/C zero axes   P pause   R reset   T auto reset")


def motion(d):
    """World velocity projected onto the pelvis heading, plus ZYX angles."""
    r = d.body("pelvis").xmat.reshape(3, 3)
    yaw = math.atan2(r[1, 0], r[0, 0])
    pitch = math.asin(max(-1., min(1., -r[2, 0])))
    roll = math.atan2(r[2, 1], r[2, 2])
    c, s = math.cos(yaw), math.sin(yaw)
    x, y = d.qvel[:2]
    # Free-joint angular velocity is body-local. Convert it to ZYX yaw rate.
    cos_pitch = math.cos(pitch)
    wy, wz = d.qvel[4:6]
    rate = ((math.sin(roll)*wy + math.cos(roll)*wz) / cos_pitch
            if abs(cos_pitch) > 1e-6 else math.nan)
    return (c*x+s*y, c*y-s*x, rate, math.degrees(roll), math.degrees(pitch), math.degrees(yaw))


def telemetry(d):
    vx, vy, rate, roll, pitch, yaw = motion(d)
    return (f"Actual vx {vx:+.2f}  vy {vy:+.2f} m/s  yaw {rate:+.2f} rad/s\n"
            f"Roll {roll:+.1f}  Pitch {pitch:+.1f}  Yaw {yaw:+.1f} deg  z {d.qpos[2]:.2f} m")


def depth_tile(sample, label):
    import numpy as np
    from PIL import Image, ImageDraw

    # Fixed 0..3 m palette. Black marks dropout, charcoal marks no hit.
    t = sample.depth / 3
    palette = ((255, 222, 84), (23, 202, 188), (45, 53, 132))
    rgb = np.stack([np.interp(t, [0, .5, 1], channel) for channel in zip(*palette)], -1)
    rgb[~sample.valid] = [35, 40, 49]
    rgb[sample.lost] = 0
    tile = Image.new("RGB", (264, 178), "#101923")
    tile.paste(Image.fromarray(rgb.astype("uint8")).resize((256, 152), 0), (4, 22))
    ImageDraw.Draw(tile).text((6, 3), "DEPTH  0-3 m    " + label,
                              fill="white")
    return np.asarray(tile)


class DepthStream:
    """Apply the same three-frame corruption history as eval_prh --profile varied."""
    def __init__(self):
        from bilnd_depth_lab.prh_v2 import Bursts
        self.source = Bursts(SEED, "cpu")
        self.last = None

    def apply(self, image, drive):
        import torch
        from dataclasses import replace
        d = drive.strength
        params = torch.tensor([[d[1]/100, d[3]/100, d[2]/100, .5]])
        clean = torch.as_tensor(image.depth / 3, dtype=torch.float32).reshape(1, -1).repeat(1, 3)
        stack, _ = self.source.apply(clean, torch.tensor([drive.fault]),
                                     torch.tensor([self.last is None]), params=params,
                                     valid=torch.as_tensor(image.valid))
        depth = stack[0, -38*64:].reshape(38, 64).numpy() * 3
        # Keep the validity mask of the held frame during freeze.
        valid = self.last.valid if drive.fault == 4 and self.last is not None else image.valid
        self.last = replace(image, depth=depth, valid=valid, lost=depth == 0)
        return stack


class Perception:
    def __init__(self, sim):
        from bilnd_depth_lab.raycaster import RayCaster
        self.policy = sim.rays
        self.preview = RayCaster(sim.m, sim.d, seed=SEED + 1)
        self.stream = DepthStream()
        self.tile = self.cache = None
        self.scan = self.rays = False
        self.hud = ""

    def sample(self, drive, stepped):
        v = drive.views
        self.scan, self.rays = "V" in v, "N" in v
        key = (self.preview.data.time, frozenset(v), drive.noise_label())
        if not stepped and key == self.cache:
            return
        self.cache = key
        if self.scan:
            if stepped and ROLE == "teacher":
                self.preview.grid = self.policy.grid
            else:
                self.preview.scan()
        self.tile = None
        visual = ROLE in ("student", "prh")
        stack = None
        if stepped and visual:
            # Advance exactly once per policy tick, even with all overlays hidden.
            stack = self.stream.apply(self.policy.image, drive)
            self.preview.image = self.stream.last
        elif self.rays or "B" in v:
            raw = self.preview.camera()
            # Paused previews must not advance the RNG, freeze buffer or input history.
            stream = self.stream if stepped else copy.deepcopy(self.stream)
            stream.apply(raw, drive)
            self.preview.image = stream.last
        if "B" in v:
            label = drive.noise_label() if drive.fault else "Clean"
            self.tile = depth_tile(self.preview.image, label)
        return stack

    def markers(self, scene):
        self.preview.draw(scene, self.scan, self.rays)

    def image(self, frame):
        if self.tile is not None:
            frame[12:190, -276:-12] = self.tile
        if self.hud:
            from PIL import Image, ImageDraw
            bar = Image.new("RGB", (416, 96), "#101923")
            ImageDraw.Draw(bar).multiline_text((6, 4), self.hud, fill="white")
            frame[12:108, 12:428] = bar


class Dashboard:
    """Render aligned rows in place, with a compact layout for split terminals."""
    def __init__(self):
        self.ansi = sys.stdout.isatty() and os.getenv("TERM") != "dumb"
        self.rows = 0
        self.last = 0.
        self.state = None

    def layout(self, drive, data, video, width, height):
        width = min(80, max(1, width - 1))
        wide = width >= 66
        mode = drive.end or ("PAUSED" if drive.paused else "RUN")
        rec = "REC" if video.encoder else ("READY" if video.enabled else "OFF")
        rows = []

        def add(line, color="37"):
            rows.append((line[:width], color))

        def rule():
            add("-" * width, "90")

        def columns(*cells):
            n = width // len(cells)
            add("".join(s.ljust(n) for s in cells).rstrip())

        def on(key):
            return "ON" if key in drive.views else "off"

        add(f"G1  /  {ROLE.upper()}  /  {TERRAIN.upper()} L{LEVEL}    {mode}", "1;96")
        auto = "ON" if drive.auto else "off"
        if drive.handover:
            add(drive.handover, "96")
        if drive.route:
            add(drive.route, "93")
        effect = "input" if ROLE in ("student", "prh") else "preview only"
        add(f"{drive.noise_label()}  [{effect}]", "93")
        add(f"Time {data.time:5.1f}s   Video {rec:<5}   Auto {auto}")
        rule()
        detailed = "M" in drive.views
        labels = ("Forward  m/s", "Lateral  m/s", "Yaw    rad/s") if wide else ("Vx m/s", "Vy m/s", "Yaw rad/s")
        actual = motion(data) if detailed else None
        n = 17 if wide else (10 if width >= 37 else 4)
        w = max(7, min(14, (width - n - 3) // 3))
        labels = labels if n > 4 else ("Vx", "Vy", "Yaw")
        title = f"{'Axis':<{n}} {'Target':>{w}}"
        if detailed:
            error = "Abs error" if wide else "Abs err"
            title += f" {'Actual':>{w}} {error:>{w}}"
        add(title, "1;97")
        for i, (name, target) in enumerate(zip(labels, drive.command())):
            row = f"{name:<{n}} {target:>+{w}.3f}"
            if detailed:
                measured = actual[i]
                row += f" {measured:>+{w}.3f} {abs(target-measured):>{w}.3f}"
            add(row, "92")
        rule()
        if height <= 11:
            add("Space stop   R reset   Ctrl+C exit", "93")
            return rows[:max(1, height-1)]
        if detailed and height >= (25 if wide else 28):
            roll, pitch, yaw = actual[3:]
            if wide:
                columns(f"Roll {roll:+.1f} deg", f"Pitch {pitch:+.1f} deg",
                        f"Yaw {yaw:+.1f} deg", f"Z {data.qpos[2]:.2f} m")
            else:
                add(f"RPY deg  {roll:+.1f}  {pitch:+.1f}  {yaw:+.1f}")
                add(f"Height   {data.qpos[2]:.2f} m")
            rule()
        if height >= 16:
            if wide:
                columns("V Grid " + on("V"), "B Depth " + on("B"), "N Rays " + on("N"), "M HUD " + on("M"))
            else:
                columns("V Grid " + on("V"), "B Depth " + on("B"))
                columns("N Rays " + on("N"), "M HUD " + on("M"))
            add("0 Clean  1 Dropout  2 Occlusion  3 Noise  4 Freeze  5 Blackout")
            add("G Toggle fault   +/- Strength")
            rule()
        if wide:
            columns("W/S  Forward +/-", "A/D  Lateral +/-", "Q/E  Yaw rate +/-")
            columns("Z    Zero forward", "X    Zero lateral", "C    Zero yaw rate")
        else:
            add("W/S Vx      A/D Vy      Q/E yaw")
            add("Z zero Vx   X zero Vy   C zero yaw")
        if wide:
            columns("P    Pause / resume", "R    Reset", "T    Auto reset")
            rule()
            add("Space  Stop all".ljust(width // 3) + "Ctrl+C  Exit", "1;96")
        else:
            add("P Pause   R Reset   T Auto reset")
            add("Space Stop all     Ctrl+C Exit", "1;96")
        if len(rows) >= height:
            rows = rows[:6]
            add("0 Clean  1 Drop  2 Mask  3 Noise  4 Freeze  5 Blackout")
            add("G Toggle  +/- Strength  B Depth  P Pause")
            add("W/S Vx      A/D Vy      Q/E yaw")
            add("Z zero Vx   X zero Vy   C zero yaw")
            add("Space Stop all     Ctrl+C Exit", "1;96")
        return rows[:max(1, height-1)]

    def show(self, drive, data, video):
        import shutil
        now = time.monotonic()
        size = shutil.get_terminal_size()
        state = (drive.panel(), drive.noise_label(), frozenset(drive.views), video.enabled, bool(video.encoder), size)
        if self.state == state and (not self.ansi or now - self.last < .2):
            return
        self.state, self.last = state, now
        rows = self.layout(drive, data, video, *size)
        if not self.ansi:
            print("\n".join(text for text, _ in rows), flush=True)
            return
        prefix = f"\033[{self.rows}A" if self.rows else ""
        output = [f"\r\033[2K\033[{color}m{text}\033[0m" for text, color in rows]
        extra = max(0, self.rows - len(rows))
        sys.stdout.write(prefix + "\n".join(output) + "\n" + "\033[2K\n"*extra +
                         (f"\033[{extra}A" if extra else ""))
        sys.stdout.flush()
        self.rows = len(rows)


@contextmanager
def terminal_controls(drive):
    """Read single keys from the foreground SSH terminal, retaining Ctrl+C."""
    import select
    import termios
    import tty

    fd = sys.stdin.fileno()
    original = termios.tcgetattr(fd)
    escape = 0

    def read_keys():
        nonlocal escape
        if not select.select([fd], [], [], 0)[0]:
            return
        data = os.read(fd, 256)
        if not data:
            raise EOFError("Control terminal disconnected")
        for code in data:
            # Ignore ANSI cursor/function keys including split ESC [ A/D sequences.
            if code == 27:
                escape = 1
            elif escape == 1:
                escape = 2 if code in (91, 79) else 0
            elif escape == 2:
                if 64 <= code <= 126:
                    escape = 0
            else:
                drive.key(code)

    try:
        tty.setcbreak(fd)
        print("Controls ready. Focus this terminal and press keys without Enter. "
              "Ctrl+C to exit.", flush=True)
        yield read_keys
    finally:
        # Drop pending movement keys and restore normal input before the save prompt.
        termios.tcsetattr(fd, termios.TCSAFLUSH, original)
        termios.tcflush(fd, termios.TCIFLUSH)


def restore(mj, sim, initial):
    # Keep the MjData object shared with the viewer and the ray caster.
    mj.mj_copyData(sim.d, sim.m, initial)
    sim.last.fill(0)
    sim.states.clear()
    sim.frames.clear()


class Recording:
    """Keep video temporary until the operator confirms at session exit."""
    def __init__(self, mj, model):
        self.mj, self.model = mj, model
        name = f"{ROLE}_{TERRAIN}_L{LEVEL}_{datetime.now():%Y%m%d_%H%M%S_%f}.mp4"
        self.path = ROOT / "logs" / "drive" / name
        self.overlays = None
        self.tempdir = None
        self.ready = False
        self.encoder = self.renderer = None
        self.steps = 0
        self.stop = False
        self.enabled = os.getenv("DRIVE_VIDEO", "1") != "0"

    def request_stop(self, *_):
        self.stop = True

    def __enter__(self):
        self.old_handler = signal.signal(signal.SIGINT, self.request_stop)
        return self

    def capture(self, data, camera, terminal=False):
        if not self.enabled:
            return
        try:
            self._write(data, camera, terminal)
        except Exception as error:
            self.enabled = False
            print(f"Recording disabled: {error}. Keyboard control continues.", flush=True)
            self._finish()

    def _write(self, data, camera, terminal):
        self.steps += 1
        if self.steps % 2 == 0 and not terminal:
            return
        if self.encoder is None:
            from imageio_ffmpeg import get_ffmpeg_exe
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.renderer = self.mj.Renderer(self.model, height=720, width=1280)
            self.tempdir = tempfile.TemporaryDirectory(prefix=".recording-", dir=self.path.parent)
            self.pending = Path(self.tempdir.name) / "session.mp4"
            self.encoder = subprocess.Popen([
                get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-n",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720",
                "-r", "25", "-i", "pipe:0", "-an", "-c:v", "libx264",
                "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                str(self.pending)], stdin=subprocess.PIPE, start_new_session=True)

        self.renderer.update_scene(data, camera=camera)
        if self.overlays:
            self.overlays.markers(self.renderer.scene)
        frame = self.renderer.render()
        if self.overlays:
            self.overlays.image(frame)
        self.encoder.stdin.write(frame.tobytes())
        if terminal:
            self.steps = 0

    def _finish(self):
        try:
            if self.encoder is not None:
                with self.encoder:
                    self.encoder.stdin.close()
                if self.encoder.returncode or not self.pending.stat().st_size:
                    raise RuntimeError(f"Video encoding failed: {self.path}")
                self.ready = True
        except Exception as error:
            print(f"Video finalization failed: {error}", flush=True)
        finally:
            self.encoder = None
            if self.renderer is not None:
                try:
                    self.renderer.close()
                except Exception as error:
                    print(f"Renderer cleanup failed: {error}", flush=True)
                self.renderer = None

    @contextmanager
    def session(self):
        # Prompt only after both the recorder and the interactive viewer have closed.
        try:
            yield self
        finally:
            self.confirm_save()

    def confirm_save(self):
        try:
            if not self.ready:
                return
            try:
                if sys.stdin.isatty() and os.name == "posix":
                    import termios
                    termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
                answer = input("\nSave this simulation video? Type y or Y to save, or press Enter to discard [y/N]: ")
            except (EOFError, KeyboardInterrupt, OSError):
                answer = ""
            if answer.strip() in ("y", "Y"):
                self.pending.replace(self.path)
                print("Video saved:", self.path, flush=True)
            else:
                print("Video discarded.", flush=True)
        finally:
            if self.tempdir is not None:
                self.tempdir.cleanup()
                self.tempdir = None
            self.ready = False

    def __exit__(self, *exc):
        try:
            self._finish()
        finally:
            signal.signal(signal.SIGINT, self.old_handler)


def configure_viewer():
    # This entry point always opens a desktop viewer. Ignore inherited headless
    # settings before MuJoCo selects its context class at import time.
    if sys.platform.startswith("linux"):
        os.environ["MUJOCO_GL"] = os.getenv("DRIVE_GL", "glfw")
        if os.environ["MUJOCO_GL"] == "glfw":
            os.environ.pop("PYOPENGL_PLATFORM", None)
        print("Drive GL:", os.environ["MUJOCO_GL"], flush=True)


def main():
    global ROLE
    args = parse_options()
    if os.name != "posix" or not sys.stdin.isatty():
        raise SystemExit("Run python drive.py in an interactive Linux or macOS terminal (SSH: use ssh -t).")
    try:
        ROLE = args.role or select_role()
        custom = args.handover is not None or args.handover_steps is not None
        if custom and ROLE != "prh":
            raise SystemExit("Handover settings require --role prh")
        path = select_checkpoint(ROLE, args.checkpoint)
        if ROLE == "prh":
            blind = select_checkpoint("blind", args.blind)
            student = select_checkpoint("student", args.student)
            print("Blind:", blind, "Student:", student)
    except (EOFError, KeyboardInterrupt):
        raise SystemExit(0)
    print(f"Policy: {ROLE.upper()}\nCheckpoint: {path}", flush=True)
    configure_viewer()
    import mujoco as mj
    import mujoco.viewer
    import numpy as np
    import torch
    from bilnd_depth_lab import course
    from bilnd_depth_lab.deployment import load_policy
    from bilnd_depth_lab.sim2sim import DT, Simulation, scene

    torch.set_num_threads(1)
    if ROLE == "prh":
        from bilnd_depth_lab.prh import load_pair
        actor, cfg, _ = load_pair(blind, student, "cpu", checkpoint=path)
        print(f"PRH {actor.version} | {path}")
        actor.heads.eval()
        if custom and actor.version != "v3":
            raise SystemExit("Handover settings require a PRH v3 checkpoint")
        if actor.version == "v3":
            if args.handover == "two_way" and actor.off("one_way"):
                raise SystemExit("This checkpoint disables handover on restoration")
            if args.handover == "one_way":
                actor.mode = "one_way"
            if args.handover_steps is not None:
                actor.handover_steps = args.handover_steps
    else:
        actor, cfg = load_policy(ROLE, path)
    model = scene(MUJOCO_DIR, TERRAIN, LEVEL, SEED)
    sim = Simulation(model, cfg["joint_ids_map"], cfg, seed=SEED)
    d = sim.d
    initial = mj.MjData(model)
    mj.mj_copyData(initial, model, d)
    drive = Drive()
    if ROLE == "prh" and actor.version == "v3":
        direction = "one_way" if actor.off("one_way") else "two_way"
        drive.handover = f"PRH v3   {direction}   {actor.handover_steps} steps"
    sensors = Perception(sim)
    dashboard = Dashboard()
    with Recording(mj, model).session() as video, torch.inference_mode(), mujoco.viewer.launch_passive(
        model, d, show_left_ui=False, show_right_ui=False
    ) as viewer, video, terminal_controls(drive) as read_keys:
        with viewer.lock():
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 3.6, -30, -20
        video.overlays = sensors
        previous = last_tile = None
        while not video.stop and viewer.is_running():
            start = time.monotonic()
            read_keys()
            reset = drive.poll()
            if reset or (drive.end and drive.auto):
                with viewer.lock():
                    restore(mj, sim, initial)
                drive.reset()
                sensors = Perception(sim)
                video.overlays = sensors
                if ROLE == "prh":
                    actor.reset()
            stepped = not drive.paused and not drive.end
            if stepped:
                obs = sim.observe("student" if ROLE == "prh" else ROLE, np.asarray(drive.command()))
                stack = sensors.sample(drive, True)
                inputs = [torch.as_tensor(obs[0], dtype=torch.float32)[None]]
                if stack is not None:
                    inputs.append(stack)
                if ROLE == "prh":
                    act, route = actor.step(*inputs)
                    action = act[0].numpy()
                    drive.report(actor, route)
                else:
                    action = actor(*inputs)[0].numpy()
                sim.step(action)
                x, y, z = d.qpos[:3]
                if d.body("pelvis").xmat[8] < math.cos(.8) or z < .2:
                    drive.end = "Fall"
                elif TERRAIN == "course":
                    drive.end = course.result(x, y, z)
            else:
                sensors.sample(drive, False)
            fault = drive.noise_label() + ("" if ROLE in ("student", "prh") else " (preview only)")
            status = ROLE.upper() + " | " + fault
            if drive.route:
                status += "\n" + drive.route
            details = drive.panel().splitlines()[1] + "\n" + telemetry(d) if "M" in drive.views else ""
            sensors.hud = status + "\n" + details if details else ""
            with viewer.lock():
                viewer.cam.lookat[:] = d.qpos[:3] + [.6, 0., -.15]
                viewer.user_scn.ngeom = 0
                sensors.markers(viewer.user_scn)
                if stepped:
                    camera = copy.copy(viewer.cam)
            if sensors.tile is not last_tile:
                if sensors.tile is None:
                    viewer.clear_images()
                else:
                    viewer.set_images((mj.MjrRect(12, 12, 264, 178), sensors.tile))
                last_tile = sensors.tile
            if stepped:
                video.capture(d, camera, bool(drive.end))
            panel = drive.panel().splitlines()[0] + "\n" + (sensors.hud or status)
            if panel != previous:
                viewer.set_texts((mj.mjtFont.mjFONT_NORMAL, None, panel, ""))
                previous = panel
            dashboard.show(drive, d, video)
            viewer.sync()
            time.sleep(max(0., DT - (time.monotonic() - start)))


if __name__ == "__main__":
    main()
