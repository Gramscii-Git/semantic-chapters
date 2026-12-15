"""Render the README's clip: the commands below, run for real on the README's example and drawn as a terminal.

Each command runs in WORKDIR under a pseudo-terminal, so jq colours its output as it does in a terminal, and the clip
shows what the command printed and nothing else. WORKDIR holds the run of "A real example" in the README:

    italy.json     the build input: the 74 passages of Wikipedia's "Italy" with their EmbeddingGemma vectors
    italy.sqlite   that build's checkpoint, every section verified
    runtime.json   that build's runtime, its embeddings endpoint serving the same EmbeddingGemma

The build resumes from the checkpoint and asks no model. The search embeds its question at the embeddings endpoint.
`semantic-chapters` and `jq` must be on PATH. The font is JetBrains Mono (https://www.jetbrains.com/lp/mono/, OFL):

    python docs/make_demo.py WORKDIR docs/demo.gif --font JetBrainsMono-Regular.ttf --bold JetBrainsMono-Bold.ttf
"""

import argparse
import os
import pty
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

COMMANDS = (
    r"""semantic-chapters build italy.json --runtime runtime.json \
    --checkpoint italy.sqlite --output italy-topics.json""",
    r"""jq -r '.topics[3,7] | "\(.number) \(.title)",
    (.sections[] | "  \(.chunk_ids | join(" ")): \(.summary.title)")' \
    italy-topics.json""",
    r"""jq '.topics[3].sections[1].summary.claims[0]' italy-topics.json""",
    r"""semantic-chapters search italy-topics.json \
    "Who designed the dome of Florence Cathedral?" \
    --runtime runtime.json --limit 3 --min-score 0.4 \
    | jq -c '{score, title: .topic.title, chunk_ids: .topic.chunk_ids}'""",
)
TITLE = "semantic-chapters — Wikipedia: Italy, 74 passages"

WIDTH, SIZE, LINE, MARGIN, BAR = 1600, 30, 44, 40, 58
BACKGROUND, BAR_COLOUR, TITLE_COLOUR = (26, 29, 35), (38, 42, 51), (140, 147, 160)
TEXT, PROMPT, CURSOR = (214, 219, 228), (110, 200, 130), (190, 196, 206)
ANSI = {30: (125, 133, 146), 31: (232, 125, 133), 32: (152, 200, 125), 33: (230, 195, 125), 34: (110, 170, 245),
        35: (200, 135, 225), 36: (95, 190, 200), 37: (225, 228, 233)}
ANSI.update({code + 60: colour for code, colour in ANSI.items()})
LIGHTS = ((237, 106, 94), (245, 191, 79), (98, 197, 84))

TYPED_PER_FRAME, TYPING_MS, BEFORE_MS, ENTER_MS = 3, 50, 500, 300
READ_MS, READ_ROW_MS = 2500, 300  # how long an output stays: time to read it, longer for a longer output
SGR = re.compile(r"\x1b\[([0-9;]*)m")


def run(command: str, workdir: Path) -> str:
    """What the command prints on a terminal: stdout and stderr through one pseudo-terminal, as a shell shows them."""
    pid, terminal = pty.fork()
    if pid == 0:
        try:
            os.chdir(workdir)
            os.execvp("bash", ["bash", "-o", "pipefail", "-c", command])
        finally:
            os._exit(127)
    output = bytearray()
    while True:
        try:
            data = os.read(terminal, 65536)
        except OSError:  # the terminal closes when the command ends
            break
        if not data:
            break
        output += data
    os.close(terminal)
    _, status = os.waitpid(pid, 0)
    text = output.decode("utf-8").replace("\r\n", "\n")
    if os.waitstatus_to_exitcode(status):
        raise SystemExit(f"{command}\nfailed:\n{text}")
    return text.rstrip("\n")


def styled(text: str) -> list[list[tuple[str, tuple]]]:
    """Each line of `text` as (character, (colour, bold)) cells, its SGR colour codes applied."""
    rows, row, style, position = [], [], (TEXT, False), 0
    for match in [*SGR.finditer(text), None]:
        for char in text[position:match.start() if match else len(text)]:
            if char == "\n":
                rows.append(row)
                row = []
            elif char == "\x1b":
                raise SystemExit(f"unexpected terminal control in {text!r}")
            else:
                row.append((char, style))
        if match is None:
            break
        colour, bold = style
        for code in [int(part) if part else 0 for part in match[1].split(";")]:
            if code == 0:
                colour, bold = TEXT, False
            elif code == 1:
                bold = True
            elif code == 22:
                bold = False
            elif code == 39:
                colour = TEXT
            elif code in ANSI:
                colour = ANSI[code]
        style, position = (colour, bold), match.end()
    return [*rows, row]


def wrap(row: list, columns: int) -> list[list]:
    """A row broken at its last space, or after its last comma, that fits `columns`, so compact JSON breaks between
    its items; each continuation is indented as the row is."""
    while row and row[-1][0] == " ":
        row = row[:-1]
    text = "".join(char for char, _ in row)
    indent = len(text) - len(text.lstrip(" "))
    rows = []
    while len(row) > columns:
        text = "".join(char for char, _ in row)
        breaks = [at for at in range(indent + 1, columns + 1) if text[at] == " " or text[at - 1] == ","]
        cut = breaks[-1] if breaks else columns
        rest = row[cut:]
        while rest[0][0] == " ":
            rest = rest[1:]
        rows.append(row[:cut])
        row = [(" ", rest[0][1])] * indent + rest
    return [*rows, row]


class Screen:
    def __init__(self, font: Path, bold: Path):
        self.fonts = {False: ImageFont.truetype(str(font), SIZE, layout_engine=ImageFont.Layout.BASIC),
                      True: ImageFont.truetype(str(bold), SIZE, layout_engine=ImageFont.Layout.BASIC)}
        self.title_font = ImageFont.truetype(str(font), 26, layout_engine=ImageFont.Layout.BASIC)
        self.cell = self.fonts[False].getlength("M")
        self.text_x = MARGIN + 2 * self.cell
        self.columns = int((WIDTH - self.text_x - MARGIN) // self.cell)
        self.rows = 0

    @property
    def height(self) -> int:
        return BAR + 30 + self.rows * LINE + 26

    def draw(self, lines: list[tuple[bool, list]]) -> Image.Image:
        """`lines` are (starts with a prompt, cells) rows; the cursor follows the last."""
        image = Image.new("RGB", (WIDTH, self.height), BACKGROUND)
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, WIDTH, BAR), fill=BAR_COLOUR)
        for number, colour in enumerate(LIGHTS):
            x = 34 + number * 34
            draw.ellipse((x - 10, BAR // 2 - 10, x + 10, BAR // 2 + 10), fill=colour)
        draw.text((WIDTH / 2, BAR / 2), TITLE, font=self.title_font, fill=TITLE_COLOUR, anchor="mm")
        y = BAR + 30
        for prompt, row in lines:
            if prompt:
                draw.text((MARGIN, y), "$", font=self.fonts[True], fill=PROMPT)
            start = 0
            while start < len(row):
                style = row[start][1]
                end = start
                while end < len(row) and row[end][1] == style:
                    end += 1
                text = "".join(char for char, _ in row[start:end])
                draw.text((self.text_x + start * self.cell, y), text, font=self.fonts[style[1]], fill=style[0])
                start = end
            y += LINE
        x = self.text_x + len(lines[-1][1]) * self.cell
        draw.rectangle((x, y - LINE + 6, x + self.cell - 2, y - 6), fill=CURSOR)
        return image


def command_rows(typed: str) -> list[tuple[bool, list]]:
    """A command as typed so far: its first line after the prompt, each continuation line below."""
    return [(number == 0, row) for number, row in enumerate(styled(typed))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("workdir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--font", type=Path, required=True)
    parser.add_argument("--bold", type=Path, required=True)
    args = parser.parse_args()

    screen = Screen(args.font, args.bold)
    scenes = []
    for command in COMMANDS:
        if any(len(row) > screen.columns for _, row in command_rows(command)):
            raise SystemExit(f"a line of this command is wider than {screen.columns} columns:\n{command}")
        output = run(command, args.workdir)
        scenes.append((command, [(False, wrapped) for row in styled(output) for wrapped in wrap(row, screen.columns)]))
    screen.rows = max(len(command_rows(command)) + len(rows) + 2 for command, rows in scenes)

    frames, durations, finals = [], [], []

    def show(lines, milliseconds):
        frames.append(screen.draw(lines))
        durations.append(milliseconds)

    for command, rows in scenes:
        show([(True, [])], BEFORE_MS)
        for length in range(TYPED_PER_FRAME, len(command) + TYPED_PER_FRAME, TYPED_PER_FRAME):
            show(command_rows(command[:length]), TYPING_MS)
        show(command_rows(command), ENTER_MS)
        show(command_rows(command) + rows + [(False, []), (True, [])], READ_MS + READ_ROW_MS * len(rows))
        finals.append(frames[-1])

    sheet = Image.new("RGB", (WIDTH, screen.height * len(finals)))
    for number, frame in enumerate(finals):
        sheet.paste(frame, (0, number * screen.height))
    palette = sheet.quantize(colors=256, method=Image.Quantize.MEDIANCUT)  # one palette, from every scene's output
    images = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    images[0].save(args.output, save_all=True, append_images=images[1:], duration=durations, loop=0)
    print(f"{args.output}: {WIDTH}x{screen.height}, {len(frames)} frames, {sum(durations) / 1000:.1f} s, "
          f"{args.output.stat().st_size / 1024:.0f} KiB")


if __name__ == "__main__":
    main()
