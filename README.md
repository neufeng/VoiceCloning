# VoiceCloning

在 Apple Silicon Mac 上用 MLX 进行中文声音复刻，对比 VoxCPM2 和 Qwen3-TTS 的生成速度、内存占用与听感。包含人声分离、转写检查和两组本地盲听页面。

## 准备环境

开发环境使用 Python 3.12 和 Metal。以下命令从仓库根目录运行，适用于全新检出的代码。已有可用的共享环境时，直接使用其 Python 解释器，避免重复安装。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

模型、音频、视频、逐字稿和运行环境均由使用者在本机准备。已有模型可用目录软链接复用。请只使用已获授权的录音。

| 本地路径 | 内容 |
| --- | --- |
| `model/` | [Qwen3-TTS 1.7B 8bit](https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit)，包含 speech_tokenizer |
| `VoxCPM2-8bit/` | [VoxCPM2 8bit](https://huggingface.co/mlx-community/VoxCPM2-8bit) |
| `ref.wav`、`ref.txt` | 第一组主音色的 24 kHz 单声道参考录音和 UTF-8 逐字稿 |
| `voices/<编号>/ref.wav`、`ref.txt` | 其他音色的录音和逐字稿，编号可查阅 `voices.json` |

## 复刻与盲听

先准备 Qwen 模型和根目录参考文件，执行 `python clone.py` 生成 `demo.wav`。双模型对比需要准备上表两种模型以及该组所有音色。

- 第一组使用根目录录音和 `mixiaoquan`。
- 第二组使用 `qiaofeng`、`bainiangzi`、`tangbohu`、`rongmomo`、`duanyu` 和 `ziwei`。

```bash
python comparison-1228/compare.py Qwen
python comparison-1228/compare.py VoxCPM2
open comparison-1228/index.html
```

将目录换成 `comparison-more` 可运行第二组。两组脚本各自指定音色编号，修改清单时同步更新对应盲听页。每次运行会覆盖该组同模型的 WAV 和 JSON 结果。JSON 中记录模型加载秒数、MLX 峰值内存、进程峰值常驻内存（GiB）及逐句耗时、时长和采样率。页面随机分配 A/B，试听后可揭晓模型。

## 辅助工具

- `python separate.py` 使用本地 `inst.onnx` 和 `params.json` 中匹配的 MDX 参数，从 44.1 kHz 双声道 `stereo.wav` 提取人声，输出 `vocals.wav`。
- `python check.py demo.wav` 使用本地 `asr/` 下的 MLX Whisper 模型进行中文转写和时间戳检查。部分音频格式需要 FFmpeg。

仓库许可见 [LICENSE](LICENSE)。模型、第三方依赖和声音素材各自的许可及使用限制仍然适用。
