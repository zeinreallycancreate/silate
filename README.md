# Silate

Local, camera-only English dictation for Linux and Windows. Silate pairs the [SuperLips](https://github.com/texjer/superlips) recognition engine with a Qt desktop app, MediaPipe tracking, a detachable mouth view and a hidden inspection window.

This is an experimental prototype for private study and non-commercial research. It can generate convincing mistakes. Review important text before sending it. See [third-party terms](THIRD_PARTY.md).

## Launch

Use a writable folder on a 64-bit x86 desktop. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) once. It manages Python 3.12 and the locked dependencies.

| System | Start | Notes |
| --- | --- | --- |
| Linux | `./run.sh` or `sh run.sh` | A recent glibc distribution such as Ubuntu 24.04. Run `sh install-desktop.sh` to add Silate to your application menu. |
| Windows | Double-click `run.cmd` | Install uv with `winget install --id astral-sh.uv -e` if needed. Reopen your terminal after installation. |

Choose **Download models** on first launch. The app downloads about 1.22 GB of weights and configuration into `models/`, verifies SHA-256 checksums and resumes interrupted transfers when supported. Budget several more GB for the runtime and package cache. After setup, you can run `.venv/bin/python -m silate` on Linux or `.venv\Scripts\python.exe -m silate` on Windows offline from this directory.

The default installation uses CPU PyTorch. For a separately managed environment with a compatible CUDA build, launch its Python directly with `-m silate`. The locked launchers restore CPU PyTorch.

## Dictate

1. Wait for **Ready**, face the camera in even light and keep your entire mouth in view.
2. To review text first, click **Start dictation**, mouth a full sentence, then click **Stop**. Edit the transcript and choose **Copy**.
3. To dictate into another app, focus the target field. Hold **F8**, wait for tracking, mouth a sentence and release. Tap F8 for hands-free phrases and tap again to stop. A pause defaults to 0.85 seconds. After 9 seconds, continuous dictation looks for a shorter natural pause before the 12-second limit.
4. Keep the target focused until decoding finishes. Global shortcut and tray sessions replace the clipboard and try Ctrl+V. Set `auto_paste = false` for clipboard-only output. Starting from the window or a video never sends a paste.
5. Use **Cancel**, Escape in the Silate window or the tray menu to discard pending output. Already delivered phrases stay in their destination. Closing the window cancels capture and hides it when a tray is available. Quit via the tray to exit. Launch again to show a hidden window.

A draft may change substantially during final beam search. Similar lip shapes, lighting, head movement, camera resolution, facial hair and short phrases all affect results. There is no microphone input. A still-mouth filter reduces false positives but cannot distinguish every movement from speech.

## Mouth view and pickup tuning

**Mouth view** opens a separate window in either mode. Silate requests a second display when available. A window manager may choose its own placement. Move the window to the desired screen and press **F11** to fill it. Both windows use one capture and one tracker. Opening the view alone shows a reference and leaves the camera off.

- Start dictation from either window. Toggle **Full face** to switch between a mouth close-up and all 478 landmarks. The mesh follows the camera image. Teal marks 20 outer points and coral marks 20 inner points.
- Toggle **Mesh**, **Points** or **IDs** separately. The IDs option labels six key points. Hover over any point to see its index and coordinates, or click to pin it. Scroll to zoom and double-click to reset. Coordinates are in the original image with relative depth.
- **Freeze** pauses this view only. Recording continues. Closing Mouth view also leaves the session running. Use **Stop** to finish.
- With dictation stopped, choose **Calibrate** to start a seven-second camera test. Relax your lips, then mouth the displayed sentence at your usual pace. Silate compares resting jitter with deliberate movement and adjusts the slider. If tracking fails or the two signals are too similar, the setting stays unchanged. Calibration never submits clips to the recognizer or sends text. Closing Mouth view cancels the test.
- The white tick on **Speech pickup** is the movement threshold. Hold still, then mouth a sentence. If the bar rarely crosses the tick while speaking, try **Sensitivity** around 1.20×. Reduce it if stillness triggers speech. This changes the live detector. Reset returns to your configured value. To keep a setting across restarts, edit `sensitivity` in [settings.toml](settings.toml).
- **Alternatives** offers other readings of your last phrase when available. A dotted underline marks words that differ from the next reading. After a switch, it compares with the previous reading. Hover over the transcript to see the comparison. Two readings can agree and still be wrong. This changes only the transcript in Silate. Text already pasted in another application stays unchanged. Editing the transcript dismisses the choices.

### What the detector uses

Silate compares mouth crops about 100 and 210 ms apart. It checks changes in lip gap, height and width relative to the face. The longer window helps with slow movement, provided there is also recent motion. Dim crops receive a bounded boost when geometry is available. It keeps a rolling 400 ms lead-in, requires sustained movement and pads the end before resampling at 25 fps. Each draft uses a short beam search that yields to final decoding. Final phrases use the configured beam size.

By default Silate considers up to ten readings. For close calls, it searches the same encoded video again with more weight on frame-level visual evidence and less on the language model. It normalizes scores separately for each list and pools support for matching transcripts. This takes extra time on the CPU. Add `second_pass = false` under `[recognition]` for faster single-pass decoding. See **Activity** in the studio for each pass and the combined result.

The default webcam request is 1280 × 720 at 30 fps with MJPEG. If the camera reports less than 20 fps, Silate requests 640 × 480. Set `camera_width` to 640, 1280 or 1920. The camera driver selects the actual supported mode. The tracker works on a smaller copy while the recognizer samples the high-resolution frame. For troubleshooting, `correct_light = false` disables phrase-wide brightness and contrast adjustment.

## Hidden tracking studio

Open [settings.toml](settings.toml), change the existing switch and save.

```toml
[internal]
studio = true
```

Silate checks the file while running. Set it to `false` to return to the compact window. Other options apply after quitting and restarting. Enabling the studio does not start the camera. Use **Start dictation** or **Open video**. File replay ignores audio.

- **Landmarks** toggles the camera overlay. **Freeze** holds the diagnostic view while capture and decoding continue.
- Drag the 3D mesh to rotate it, scroll to zoom, double-click to reset, or select **Focus lips**. The idle reference mesh changes to estimated face geometry during tracking. The surface uses 468 vertices. The full 478 points, including the iris landmarks, are available in **Points**. Depth is relative, not a physical distance.
- The mouth map highlights the outer contour in teal and the inner contour in coral. Gold marks a possible visible tongue region from a color heuristic inside the lip opening. It can confuse other tissue with the tongue. An ordinary webcam cannot observe the tongue behind closed lips or measure its internal 3D position. This cue is diagnostic only.
- **Model input** shows the live aligned 88 × 88 center crop. **Frames** shows the actual resampled input after lighting correction and before tensor normalization. The preview is mirrored for positioning, while the model sees the original orientation. **Motion history** shows image change and the inner lip gap divided by mouth width. **Expressions** lists all 52 coefficients. Paired meters average left and right.
- **Activity** records tracking transitions, pause decisions, encoder dimensions, drafts, timings and paste attempts. **Decoder** shows up to five distinct candidates. **Frames** lets you scrub the last phrase at 25 fps and inspect the best CTC token at each frame. A blank emits nothing. The percentage is a per-frame token probability, not transcript accuracy.

## Desktop integration

- Windows uses RegisterHotKey. X11 uses an X key grab and XTest. Choose another function key in the file if a shortcut is occupied. Set `hotkey = "off"` to skip registration.
- Wayland asks the GlobalShortcuts portal for the configured key. Your desktop may require approval or a manual binding. Install `wl-clipboard` for background clipboard access and `wtype` for automatic paste on compatible compositors. If pasting is blocked, paste manually or use the window's Copy button.
- For Hyprland or another shortcut manager, set `hotkey = "off"` and bind a key to the absolute path of `run.sh` with the argument `--toggle`. A second binding can use `--cancel`. These same-user commands require Silate to be running. They work without root access.
- If the camera fails, close other camera apps, check camera access for desktop apps and change `camera = 0` to another device index. On Linux, install missing Qt/OpenGL and PortAudio runtime libraries if imports fail. For example, Ubuntu users may need `libegl1 libgl1 libportaudio2 libxcb-cursor0 libxkbcommon-x11-0`.
- Windows users can run `uv run --frozen python -m silate` in a terminal for startup diagnostics. The Microsoft Visual C++ x64 runtime may be required.

## Data and settings

Video frames stay in memory. Silate writes no camera recordings, transcript history or diagnostic logs to disk. Debug mode keeps the last decoded grayscale mouth sequence in memory for inspection until Clear, the next capture, disabling the studio or quitting. The clipboard and any clipboard manager can retain copies independently.

The models run locally. Optional `ollama` cleanup sends text to an installed Ollama service at `127.0.0.1:11434`. Leave it empty to disable cleanup. Use a local model if you want offline operation. Custom `words` are applied even without Ollama. When you supply terms, Silate runs both searches even if the first has a clear winner and gives a small bonus to whole-term matches. In single-pass mode it considers up to eight readings with vocabulary enabled. Stronger predictions outside that margin keep their rank. The subsequent approximate lip-shape spelling match may replace unintended words.

Remove the project folder to remove the models and environment. If you installed the Linux launcher, also delete `~/.local/share/applications/app.silate.Silate.desktop` or the corresponding file under `$XDG_DATA_HOME`.

## Development

```sh
uv sync --locked
uv run ruff check silate tests
uv run python -m pytest -q
```

To load an upgrade, save any text you need, use **Quit** in the tray and start Silate again. Closing the main window leaves the old code running.

Tests use Qt offscreen and require no webcam. To exercise both real models, first install the weights and set `SILATE_TEST_VIDEO` to a short local video of a speaking face before running pytest. Linux and Windows jobs are defined in [.github/workflows/check.yml](.github/workflows/check.yml).

### Decoder evaluation for 0.3.0

For a local check of the default ranking change, I used the first 130 already-cropped grayscale sequences from [mattymchen/lrs3-test](https://huggingface.co/datasets/mattymchen/lrs3-test) in dataset order. The first 40 informed the choice of scoring strategy. The next 90 had 734 reference words. This checks decoding on recorded English speech. It does not test webcam pickup or predict the error rate for silent mouthing.

| Search | Word errors on the 90 held-out clips | Word error rate |
| --- | ---: | ---: |
| Original top reading | 157 | 21.39% |
| Combined ranking | 156 | 21.25% |

Both used the same model, beam of 30, default light correction and 25 fps. I compared the top reading of the original search with the result of pooling the two candidate lists. The second search ran for 73 of 90 clips. The comparison used word-level edit distance after uppercasing and splitting on whitespace. No custom terms, audio or text cleanup were used. The one-word difference is too small to establish a general accuracy gain.
