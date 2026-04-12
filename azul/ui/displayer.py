# SPDX-License-Identifier: GPL-3.0-or-later
# Derived from upstream projects in chronological order:
# 1) Michelle Blom's AZUL repository (core baseline).
# 2) Guang Hu and Ruihan Zhang's AZUL fork (GUI/runtime improvements).
# 3) Aaron Yau, Alan Ung and Aoqi Zuo's Azul-MCTS-AI fork.
# Upstream Yau et al. note:
# - Minor displayer differences and resource format conversion from PNG to GIF.
# Modified in this repository by Marcel Hülsberg, 2026.
# Summary of local modifications:
# - Migrated imports and module usage to the current `azul.*` package layout.
# - Added interactive I/O bridge for GUI click events and source/destination selection support.
# - Reworked GUI lifecycle (init/close/continue flow, history navigation, focus handling).
# - Adjusted move/state updates and display refresh behavior for current engine/UI integration.
"""UI displayer utilities for Azul."""

import copy
import sys
import time
import tkinter

try:
    import msvcrt
except ImportError:  # pragma: no cover - non-Windows fallback
    msvcrt = None

from azul.engine.model import PlayerState
from azul.ui.click_tokens import TILE_INDEX_TO_SHORT, click_id_for_factory_tile
from azul.config import AZUL_RESOURCES_DIR
from azul.ui.click_events import ClickEventBroker
from azul.ui.interactive_io import InteractiveIO
from azul.ui.interaction_tokens import CLICK_QUIT_BUTTON, floor_line_click_id, pattern_line_click_id
from azul.ui import utils
from azul.engine.utils import MoveToString, MoveType
from azul.ui.utils import PlayerBoard, PlayerToString

FLOOR_LINE_INDEX = 5
EMPTY_FACTORY_TILE_GRAYSCALE_STRENGTH = 0.5


def _to_rgb(pixel):
    if isinstance(pixel, tuple):
        return pixel

    if pixel.startswith("#"):
        return tuple(int(pixel[i:i + 2], 16) for i in (1, 3, 5))

    return (0, 0, 0)


def _make_grayscale_image(image, grayscale_strength: float = 1.0):
    """Return a grayscale copy faded toward white as strength approaches 0."""
    grayscale_strength = max(0.0, min(1.0, grayscale_strength))
    gray_image = tkinter.PhotoImage(width=image.width(), height=image.height())
    for x in range(image.width()):
        for y in range(image.height()):
            if image.transparency_get(x, y):
                gray_image.transparency_set(x, y, True)
                continue
            red, green, blue = _to_rgb(image.get(x, y))
            luminance = int(0.299 * red + 0.587 * green + 0.114 * blue)
            visible_luminance = round(255 + (luminance - 255) * grayscale_strength)
            gray_image.put(
                f"#{visible_luminance:02x}{visible_luminance:02x}{visible_luminance:02x}",
                (x, y),
            )
    return gray_image


class GameDisplayer:

    def __init__(self):
        pass

    def InitDisplayer(self, runner):
        pass

    def ExcuteMove(self, i, move, game_state):
        pass

    def TimeOutWarning(self, runner, id):
        pass

    def StartRound(self, game_state):
        pass

    def EndRound(self, game_state):
        pass

    def EndGame(self, game_state):
        pass

    def Close(self):
        pass

    def GetInteractiveIO(self) -> InteractiveIO:
        return InteractiveIO()


class GUIGameDisplayer(GameDisplayer):

    def __init__(self, delay=0.1, keep_console_focus: bool = False):
        self.delay = delay
        self.root = None
        self.keep_console_focus = keep_console_focus
        self._previous_foreground_hwnd = None
        self.current_game_index = 1
        self.total_games = 1
        self._source_slot_widgets: dict[str, tkinter.Widget] = {}
        self._highlighted_source_token: str | None = None
        self._click_events = ClickEventBroker()
        self._window_icon = None

    def SetGameProgress(self, current_game_index: int, total_games: int):
        self.current_game_index = current_game_index
        self.total_games = total_games

    def InitDisplayer(self, runner):
        self.Close()
        self._continue_button = None
        self._source_slot_widgets = {}
        self._highlighted_source_token = None
        self._previous_foreground_hwnd = self._GetForegroundWindowHandle()
        self._build_root_window()
        self._load_assets()
        self._build_factory_panel()
        self._build_player_boards(runner)
        self._build_scoreboard()
        self.game_state_history = []
        self.round_num = 0
        self.root.protocol("WM_DELETE_WINDOW", self._OnWindowClose)
        self._RefreshRoot()
        self._RestoreConsoleFocus()

    def _build_root_window(self):
        self.root = tkinter.Tk()
        self.center_token = True
        self.root.title("AZUL assignment ------ COMP90054 AI Planning for Autononmy")
        self._window_icon = tkinter.PhotoImage(file=str(AZUL_RESOURCES_DIR / "azul_bpj_icon.gif"))
        self.root.tk.call('wm', 'iconphoto', self.root._w, self._window_icon)
        self.root.geometry("1300x700")
        # self.root.resizable(width=False, height=False)

    def _load_assets(self):
        self.tile_images = []
        self.tile_images.append(tkinter.PhotoImage(file=str(AZUL_RESOURCES_DIR / "blue_tile_mini.gif")))
        self.tile_images.append(tkinter.PhotoImage(file=str(AZUL_RESOURCES_DIR / "yellow_tile_mini.gif")))
        self.tile_images.append(tkinter.PhotoImage(file=str(AZUL_RESOURCES_DIR / "red_tile_mini.gif")))
        self.tile_images.append(tkinter.PhotoImage(file=str(AZUL_RESOURCES_DIR / "black_tile_mini.gif")))
        self.tile_images.append(tkinter.PhotoImage(file=str(AZUL_RESOURCES_DIR / "white_tile_mini.gif")))
        self.tile_images.append(tkinter.PhotoImage(file=str(AZUL_RESOURCES_DIR / "start_tile_mini.gif")))
        self.tile_images.append(tkinter.PhotoImage(file=str(AZUL_RESOURCES_DIR / "penalty_tile_mini.gif")))
        self.grayscale_tile_images = [
            _make_grayscale_image(image, EMPTY_FACTORY_TILE_GRAYSCALE_STRENGTH) for image in self.tile_images
        ]

        self.player_borad_img = tkinter.PhotoImage(file=str(AZUL_RESOURCES_DIR / "player_board_mini.gif"))
        self.m_img = tkinter.PhotoImage(file=str(AZUL_RESOURCES_DIR / "multiplication_mini.gif"))

    def _build_factory_panel(self):
        # factory
        self.fb_frame = tkinter.Frame(self.root)
        self.fb_frame.grid(row=0, column=0, sticky=tkinter.W + tkinter.E)

        self.board_factories = []
        self.ft_num = []
        for i in range(5):
            self.ft_num.append([tkinter.StringVar() for _ in range(5)])
        self.ft_num.append([tkinter.StringVar() for _ in range(6)])
        for row in self.ft_num:
            for var in row:
                var.set("0")

        for i in range(5):
            factory = utils.BoardFactory(i)
            factory.factory_displayer = tkinter.Frame(self.fb_frame,
                                                      highlightbackground="black",
                                                      highlightcolor="black",
                                                      highlightthickness=3,
                                                      borderwidth=2)
            factory.factory_displayer.grid(row=i, column=0)
            # factory.factory_displayer.grid_propagate(False)
            self._GenerateFactory(factory, i, 5)
            self._BindFactoryClick(factory.factory_displayer, i, None)
            self.board_factories.append(factory)
        self.cf_board = utils.BoardFactory(6)
        self.cf_board.factory_displayer = tkinter.Frame(self.fb_frame,
                                                        highlightbackground="black",
                                                        highlightcolor="black",
                                                        highlightthickness=3)
        self.cf_board.factory_displayer.grid(row=5, column=0)
        self._GenerateFactory(self.cf_board, 5, 6)
        self._BindFactoryClick(self.cf_board.factory_displayer, "center", None)

    def _build_player_boards(self, runner):
        # player board
        self.pb_frame = tkinter.Frame(self.root)
        self.pb_frame.grid(row=0, column=1, sticky=tkinter.W + tkinter.E)

        self.player_board = []
        # assert(len(player_list) == 2)
        for i in range(2):
            name = tkinter.StringVar()
            name.set("Player (" + str(i) + "): " + str(runner.players_namelist[i]) + "")
            pb1 = utils.PlayerBoard(i, tkinter.Canvas(self.pb_frame, width=405, height=265),
                                    tkinter.Entry(self.pb_frame, textvariable=name, width=40))
            pb1.naming.grid(row=i * 2, column=0)
            pb1.display_board.grid(row=i * 2 + 1, column=0)
            pb1.display_board.create_image(0, 0, anchor=tkinter.NW, image=self.player_borad_img)
            self._BindPlayerBoardClickRegions(pb1)

            self.player_board.append(pb1)

    def _build_scoreboard(self):
        # scoreboard
        self.sb_frame = tkinter.Frame(self.root)
        self.sb_frame.grid(row=0, column=2, sticky=tkinter.N + tkinter.E)

        self.sb_header = tkinter.Frame(self.sb_frame)
        self.sb_header.pack(side=tkinter.TOP, fill=tkinter.X)
        self.quit_button = tkinter.Button(
            self.sb_header,
            text="X",
            font=("TkDefaultFont", 11, "bold"),
            width=2,
            command=self._OnQuitButtonClick,
        )
        self.quit_button.pack(side=tkinter.RIGHT, padx=6, pady=4)

        self.scrollbar = tkinter.Scrollbar(self.sb_frame, orient=tkinter.VERTICAL)

        self.move_box = tkinter.Listbox(self.sb_frame,
                                        name="moves:",
                                        height=37,
                                        width=88,
                                        selectmode="single",
                                        borderwidth=4,
                                        yscrollcommand=self.scrollbar.set)
        self.scrollbar.config(command=self.move_box.yview, troughcolor="white", bg="white")
        self.scrollbar.pack(side=tkinter.RIGHT, fill=tkinter.Y)
        self.move_box.pack(side=tkinter.LEFT, fill=tkinter.BOTH, expand=1)
        # self.move_box.configure(exportselection=False)
        # self.move_box.configure(state=tkinter.DISABLED)

        # self.move_box.grid(row=0, column=3, rowspan=3, sticky=tkinter.N+tkinter.E)

        # self.fb_frame.grid_propagate(0)
        # self.root.grid_propagate(0)

    def PollClickEvent(self) -> str | None:
        return self._click_events.poll()

    def GetInteractiveIO(self) -> InteractiveIO:
        return InteractiveIO(
            ui_pump=self._RefreshRoot,
            click_event_poll=self.PollClickEvent,
            set_source_highlight=self.SetSelectedSourceToken,
            clear_source_highlight=self.ClearSelectedSourceToken,
        )

    def _RefreshRoot(self):
        if self.root is None:
            return
        try:
            if self.root.winfo_exists():
                self.root.update_idletasks()
                self.root.update()
        except tkinter.TclError:
            self.root = None

    def _RestoreConsoleFocus(self):
        if not self.keep_console_focus:
            return
        if sys.platform != "win32":
            return
        try:
            import ctypes
            if self._previous_foreground_hwnd:
                ctypes.windll.user32.SetForegroundWindow(self._previous_foreground_hwnd)
                return
            hwnd = ctypes.windll.kernel32.GetConsoleWindow()
            if hwnd:
                ctypes.windll.user32.SetForegroundWindow(hwnd)
        except Exception:
            pass

    def _GetForegroundWindowHandle(self):
        if sys.platform != "win32":
            return None
        try:
            import ctypes
            return ctypes.windll.user32.GetForegroundWindow()
        except Exception:
            return None

    def _InsertState(self, text, game_state):
        text = text.replace("\n ", "")
        self.game_state_history.append(copy.deepcopy(game_state))
        self.move_box.insert(tkinter.END, text)
        self.move_box.see(tkinter.END)
        self.move_box.selection_clear(0, last=None)

    def _GenerateFactory(self, parent, index, size):

        for j in range(size):
            tf = tkinter.Frame(parent.factory_displayer,
                               highlightbackground="grey",
                               highlightcolor="grey",
                               highlightthickness=2,
                               borderwidth=2,
                               width=39,
                               height=80)
            tf.grid(row=0, column=j)
            td = tkinter.Canvas(tf, width=35, height=35)
            tile_image = self.grayscale_tile_images[j] if j < 5 else self.tile_images[j]
            tile_image_id = td.create_image(0, 0, anchor=tkinter.NW, image=tile_image)
            parent.tile_displayer.append((td, tile_image_id))
            td.grid(row=0, column=0)
            m = tkinter.Canvas(tf, width=35, height=15)
            m.create_image(10, 0, anchor=tkinter.NW, image=self.m_img)
            m.grid(row=1, column=0)
            num = tkinter.Label(tf, textvariable=self.ft_num[index][j], borderwidth=4, relief=tkinter.SUNKEN)
            num.grid(row=2, column=0)
            is_first_player_token_slot = index == 5 and j == 5
            if index in (0, 1, 2, 3, 4, 5) and j in TILE_INDEX_TO_SHORT and not is_first_player_token_slot:
                source = str(index + 1) if index < 5 else "0"
                token = f"{source}{TILE_INDEX_TO_SHORT[j]}"
                self._source_slot_widgets[token] = tf
            if not is_first_player_token_slot:
                self._BindFactoryClick(tf, index, j)
                self._BindFactoryClick(td, index, j)
                self._BindFactoryClick(m, index, j)
                self._BindFactoryClick(num, index, j)

    def SetSelectedSourceToken(self, token: str):
        if token == self._highlighted_source_token:
            return
        self.ClearSelectedSourceToken()
        widget = self._source_slot_widgets.get(token)
        if widget is None:
            return
        widget.config(highlightbackground="blue", highlightcolor="blue", highlightthickness=4)
        self._highlighted_source_token = token
        self._RefreshRoot()

    def ClearSelectedSourceToken(self):
        if self._highlighted_source_token is None:
            return
        widget = self._source_slot_widgets.get(self._highlighted_source_token)
        if widget is not None:
            widget.config(highlightbackground="grey", highlightcolor="grey", highlightthickness=2)
        self._highlighted_source_token = None
        self._RefreshRoot()

    def _SetLastClickedButton(self, button_id):
        self._click_events.push(button_id)
        print(f"GUI click: {button_id}", flush=True)

    def _BindFactoryClick(self, widget, factory_id, tile_index):
        widget.bind("<Button-1>", lambda _event, fid=factory_id, tid=tile_index: self._OnFactoryClick(fid, tid))

    def _OnFactoryClick(self, factory_id, tile_index):
        self._SetLastClickedButton(click_id_for_factory_tile(factory_id, tile_index))

    def _BindPlayerBoardClickRegions(self, player_board):
        canvas = player_board.display_board
        for line_idx in range(5):
            row = player_board.playing_board[line_idx]
            xs = [tile.x for tile in row.tiles]
            ys = [tile.y for tile in row.tiles]
            x1 = min(xs)
            y1 = min(ys)
            x2 = max(xs) + 35
            y2 = max(ys) + 35
            tag = f"pattern_line_{player_board.player_id}_{line_idx}"
            canvas.create_rectangle(x1, y1, x2, y2, outline="", fill="", tags=(tag, ))
            canvas.tag_bind(
                tag,
                "<Button-1>",
                lambda _event, pid=player_board.player_id, lid=line_idx: self._OnPatternLineClick(pid, lid),
            )
        floor_row = player_board.playing_board[FLOOR_LINE_INDEX]
        xs = [tile.x for tile in floor_row.tiles]
        ys = [tile.y for tile in floor_row.tiles]
        x1 = min(xs)
        y1 = min(ys)
        x2 = max(xs) + 35
        y2 = max(ys) + 35
        floor_tag = f"floor_line_{player_board.player_id}"
        canvas.create_rectangle(x1, y1, x2, y2, outline="", fill="", tags=(floor_tag, ))
        canvas.tag_bind(
            floor_tag,
            "<Button-1>",
            lambda _event, pid=player_board.player_id: self._OnFloorLineClick(pid),
        )

    def _OnPatternLineClick(self, player_id, line_idx):
        self._SetLastClickedButton(pattern_line_click_id(player_id, line_idx + 1))

    def _OnFloorLineClick(self, player_id):
        self._SetLastClickedButton(floor_line_click_id(player_id))

    def _OnQuitButtonClick(self):
        self._SetLastClickedButton(CLICK_QUIT_BUTTON)

    def _OnWindowClose(self):
        self._SetLastClickedButton(CLICK_QUIT_BUTTON)
        self._DestroyRootSafely()

    def _DestroyRootSafely(self):
        try:
            if self.root is not None and self.root.winfo_exists():
                self.root.destroy()
        except tkinter.TclError:
            pass
        self.root = None

    def _UpdateFactory(self, game_state):
        inuses = [False] * 6

        # color
        for i in range(5):
            # tile num by factory
            for j in range(5):
                tile_count = game_state.factories[j].tiles[i]
                self.ft_num[j][i].set(str(tile_count))
                self._SetFactoryTileImage(self.board_factories[j], i, tile_count > 0)
                if tile_count > 0:
                    inuses[j] = True
            centre_tile_count = game_state.centre_pool.tiles[i]
            self.ft_num[5][i].set(str(centre_tile_count))
            self._SetFactoryTileImage(self.cf_board, i, centre_tile_count > 0)
            if centre_tile_count > 0:
                inuses[-1] = True

        if game_state.next_first_player != -1:
            self.ft_num[5][5].set("0")
            self._SetFactoryTileImage(self.cf_board, 5, False)
        else:
            self.ft_num[5][5].set("1")
            self._SetFactoryTileImage(self.cf_board, 5, True)

        for i, inuse in enumerate(inuses[:-1]):
            if inuse:
                self.board_factories[i].factory_displayer.config(highlightbackground="red")
            else:
                self.board_factories[i].factory_displayer.config(highlightbackground="black")

        if inuses[-1]:
            self.cf_board.factory_displayer.config(highlightbackground="red")
        else:
            self.cf_board.factory_displayer.config(highlightbackground="black")

    def _SetFactoryTileImage(self, factory, tile_index: int, in_stock: bool) -> None:
        tile_canvas, tile_image_id = factory.tile_displayer[tile_index]
        image = self.tile_images[tile_index] if in_stock else self.grayscale_tile_images[tile_index]
        tile_canvas.itemconfig(tile_image_id, image=image)

    def _UpdateLine(self, tile_num: int, play_board: PlayerBoard, line_id: int, tile_id: int) -> None:

        for i, tile in enumerate(play_board.playing_board[line_id].tiles):
            if not tile.empty:
                play_board.display_board.delete(tile.content)
                tile.empty = True
            if i < tile_num:
                tile.empty = False
                tile.content = play_board.display_board.create_image(tile.x,
                                                                     tile.y,
                                                                     anchor=tkinter.NW,
                                                                     image=self.tile_images[tile_id])
                play_board.display_board.update()

    def _UpdateFloorLine(self, plr_state: PlayerState, play_board: PlayerBoard) -> None:
        floor_tiles = iter(plr_state.floor_tiles)
        for i, tile in enumerate(play_board.playing_board[FLOOR_LINE_INDEX].tiles):
            if not tile.empty:
                play_board.display_board.delete(tile.content)
                tile.empty = True
            if plr_state.floor[i] == 0:
                continue
            tile.empty = False
            tile_id = 5 if plr_state.first_player_token_floor_index == i else int(next(floor_tiles))
            tile.content = play_board.display_board.create_image(
                tile.x,
                tile.y,
                anchor=tkinter.NW,
                image=self.tile_images[tile_id],
            )
        play_board.display_board.update()

    def _UpdateScoringLine(self, play_board, index, cells):
        tt = 0
        cc = 17  # circle center
        cs = 10  # circle size

        for x, (t, c) in enumerate(zip(play_board.scoring_board[index].tiles, cells)):
            if not t.empty:
                for content in t.content:
                    play_board.display_board.delete(content)
                t.empty = True

            if c != 0 and t.empty:
                t.empty = False
                tt = (5 + x - index + 1) % 5 - 1
                if tt < 0:
                    tt = tt + 5
                t.content = [
                    play_board.display_board.create_image(t.x, t.y, anchor=tkinter.NW, image=self.tile_images[tt]),
                    play_board.display_board.create_oval(t.x + cc - cs,
                                                         t.y + cc - cs,
                                                         t.x + cc + cs,
                                                         t.y + cc + cs,
                                                         fill="lawn green")
                ]
                play_board.display_board.update()

    def _DisplayState(self, game_state):

        # update player board one by one
        for _, (ps, pb) in enumerate(zip(game_state.players, self.player_board)):

            # update playing board
            for line_num in range(ps.GRID_SIZE):
                self._UpdateLine(ps.lines_number[line_num], pb, line_num, ps.lines_tile[line_num])

            self._UpdateFloorLine(ps, pb)

            # update the scoring board

            for i in range(5):
                cells = [ps.grid_state[i][j] for j in range(5)]
                self._UpdateScoringLine(pb, i, cells)

        self._UpdateFactory(game_state)

    def StartRound(self, game_state):
        self._DisplayState(game_state)
        self._RefreshRoot()
        self.round_num = self.round_num + 1
        self._InsertState("~~~~~~~~~~~~~~~Start of round: " + str(self.round_num) + "~~~~~~~~~~~~~~~", game_state)
        time.sleep(self.delay)

    def ExcuteMove(self, player_id, move, game_state):
        movement = move[2]
        plr_state = game_state.players[player_id]
        if movement.num_to_pattern_line > 0:
            line_id = movement.pattern_line_dest
            current_tiles_in_line = plr_state.lines_number[line_id]
            self._UpdateLine(
                current_tiles_in_line,
                self.player_board[player_id],
                line_id,
                movement.tile_type,
            )

        if move[0] == MoveType.TAKE_FROM_CENTRE and self.center_token:
            self.center_token = False

        if move[0] == MoveType.TAKE_FROM_CENTRE or movement.num_to_floor_line > 0:
            self._UpdateFloorLine(plr_state, self.player_board[player_id])

        self._InsertState(MoveToString(player_id, move), game_state)

        self._UpdateFactory(game_state)
        self._RefreshRoot()

        time.sleep(self.delay)

    def TimeOutWarning(self, runner, id):
        self._InsertState("Player {} time out, {} out of {}".format(id, runner.warnings[id], runner.warning_limit),
                          runner.game_state)
        if id == 0:
            self.move_box.itemconfig(tkinter.END, {'bg': 'red', 'fg': 'blue'})
        else:
            self.move_box.itemconfig(tkinter.END, {'bg': 'blue', 'fg': 'yellow'})
        pass

    def EndRound(self, game_state):
        self.center_token = True
        self._DisplayState(game_state)
        self._RefreshRoot()
        self._InsertState("--------------End of round-------------", game_state)
        for i, plr_state in enumerate(game_state.players):
            self._InsertState("Current score for Player {}: {}".format(i, plr_state.score), game_state)
        time.sleep(self.delay)
        pass

    def EndGame(self, game_state):
        self._InsertState("--------------End of game-------------", game_state)
        for i, plr_state in enumerate(game_state.players):
            self._InsertState("Final score with bonus for Player {}: {}".format(i, plr_state.score), game_state)

        # text display for multiple games
        # result = "Final score with bonus for"
        # for i,plr_state in enumerate(game_state.players):
        #     result = result + " Player "+str(i)+": "+str(plr_state.score)+"; "
        # print(result+"\n")

        self.focus = None

        def OnHistorySelect(event):
            w = event.widget
            self.focus = int(w.curselection()[0])
            if self.focus < len(self.game_state_history):
                self._DisplayState(self.game_state_history[self.focus])

        def OnHistoryMove(event):
            if event.keysym == "Up":
                if self.focus > 0:
                    self.move_box.select_clear(self.focus)
                    self.focus -= 1
                    self.move_box.select_set(self.focus)
                    if self.focus < len(self.game_state_history):
                        self._DisplayState(self.game_state_history[self.focus])
            if event.keysym == "Down":
                if self.focus < len(self.game_state_history) - 1:
                    self.move_box.select_clear(self.focus)
                    self.focus += 1
                    self.move_box.select_set(self.focus)
                    self._DisplayState(self.game_state_history[self.focus])

        self.move_box.bind('<<ListboxSelect>>', OnHistorySelect)
        self.move_box.bind('<Up>', OnHistoryMove)
        self.move_box.bind('<Down>', OnHistoryMove)
        self._RefreshRoot()

        self._continue_requested = False
        continue_button = getattr(self, "_continue_button", None)
        button_is_usable = False
        if continue_button is not None:
            try:
                button_is_usable = bool(continue_button.winfo_exists())
            except tkinter.TclError:
                button_is_usable = False
        if not button_is_usable:
            button_parent = self.pb_frame if self.pb_frame.winfo_exists() else self.root
            self._continue_button = tkinter.Button(
                button_parent,
                text="Continue",
                font=("TkDefaultFont", 14, "bold"),
                width=16,
                height=2,
                command=self._OnContinueAfterGame,
            )
            self._continue_button.place(relx=0.5, rely=0.5, anchor=tkinter.CENTER)
        button_text = "Quit" if self.current_game_index >= self.total_games else "Continue"
        self._continue_button.config(text=button_text)
        self.root.protocol("WM_DELETE_WINDOW", self._OnContinueAfterGame)
        self._WaitForContinue()
        pass

    def _OnContinueAfterGame(self):
        self._continue_requested = True

    def _WaitForContinue(self):
        print("To continue, please press <Enter> (or click Continue in the GUI).", flush=True)
        if msvcrt is not None and sys.stdin.isatty():
            while not self._continue_requested:
                self._RefreshRoot()
                if not msvcrt.kbhit():
                    time.sleep(0.02)
                    continue
                key = msvcrt.getwch()
                if key in ("\x00", "\xe0"):
                    if msvcrt.kbhit():
                        msvcrt.getwch()
                    continue
                if key in ("\r", "\n"):
                    print()
                    break
            self._continue_requested = True
            return
        input("To continue, please press <Enter>\n")
        self._continue_requested = True

    def Close(self):
        self._DestroyRootSafely()
        self._previous_foreground_hwnd = None
        self._continue_button = None
        self._source_slot_widgets = {}
        self._highlighted_source_token = None
        self._click_events.clear()
        self._window_icon = None


class TextGameDisplayer(GameDisplayer):

    def __init__(self):
        print("--------------------------------------------------------------------")
        return

    def InitDisplayer(self, runner):
        pass

    def StartRound(self, game_state):
        pass

    def ExcuteMove(self, i, move, game_state):
        plr_state = game_state.players[i]
        print("\nPlayer {} has chosen the following move:".format(i))
        print(MoveToString(i, move))
        print("")

        print("The new player state is:")
        print(PlayerToString(i, plr_state))
        print("--------------------------------------------------------------------")

    def TimeOutWarning(self, runner, id):
        print("Player {} Time Out, {} out of {}.".format(id, runner.warnings[id], runner.warning_limit))

    def EndRound(self, state):
        print("ROUND HAS ENDED")
        print("--------------------------------------------------------------------")

    def EndGame(self, game_state):
        print("GAME HAS ENDED")
        print("--------------------------------------------------------------------")
        for plr_state in game_state.players:
            print("Score for Player {}: {}".format(plr_state.id, plr_state.score))
