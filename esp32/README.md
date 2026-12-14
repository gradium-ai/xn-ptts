# Phonon on the ESP32-P4 (experimental)

A C port of Phonon that speaks in real time on the ESP32-P4's two cores. It is written for one
model shape, a 256-wide flow LM of 6 layers with the small Mimi decoder, and `export.py` refuses
any other. The app is set up for Waveshare's ESP32-P4-WIFI6-Touch-LCD-3.5 (32 MB PSRAM, 16 MB
flash, an ES8311 codec). Another board needs its speaker pins in `app/main/speaker.c`.

## What is here

- `export.py` writes a checkpoint as one blob for the board.
- `phonon.c` is the model, the same code on the board and on a computer. `sea16.inc` and
  `mimi16.inc` are the decoder's fixed-point parts, and the `*_pie.h` and `kernels_p4.h` files their
  loops on the ESP32-P4's vector unit.
- `app/` is the ESP-IDF app. It reads the blob from flash into PSRAM, speaks the sentences in
  `app/main/prompts.h` and streams each one to the speaker while it is generated.
- `host.c` runs the same model on a computer, to check a blob and the sentences before flashing.

The text is prepared on a computer: ptts's `esp32_prompts` example normalizes, splits and tokenizes
it as every frontend does, and writes `prompts.h`. The board does not tokenize text.

## Numerics

Every linear and conv has int8 weights with one scale per output channel. The flow LM quantizes its
inputs to int8 with one scale per row, and its attention keeps q, k and v in int8. The Mimi
transformer and SEANet keep their streams in int16 with a scale, in the vector unit's fixed-point
arithmetic. This is more quantization than ptts's q8 path, so the board's speech differs a little
from what ptts says.

## Build and run

You need ESP-IDF 5.5, Python with numpy, and a model folder with `config.json`, `tokenizer.json`,
`model.safetensors` and `default-voice.safetensors`.

1. Write the blob:

   ```
   python3 esp32/export.py "$MODEL_DIR" phonon.bin
   ```

2. Write the sentences the board speaks:

   ```
   cargo run --release -p ptts --example esp32_prompts --features hf -- \
       --model "$MODEL_DIR" --lang en -o esp32/app/main/prompts.h "Hello from Phonon."
   ```

3. Optionally, check both on the computer. This writes `out_1.wav`, `out_2.wav` and so on:

   ```
   cc -O2 -I esp32/app/main esp32/host.c esp32/phonon.c -lm -o phonon_host
   ./phonon_host phonon.bin out
   ```

4. Build the app, flash it and the blob, and watch the board:

   ```
   cd esp32/app
   idf.py build flash
   esptool.py --chip esp32p4 write_flash 0x200000 ../../phonon.bin
   idf.py monitor
   ```

   The blob goes to the `model` partition (`partitions.csv`). It only needs flashing again when it
   changes. After each sentence the board prints the time per 80 ms frame and the real-time factor.
   `idf.py -DPHONON_MUTE=1 build` makes an app that plays silence with the same timing.

`sdkconfig.defaults` is for chip revisions before v3, which run at 360 MHz. A v3 chip needs
`CONFIG_ESP32P4_SELECTS_REV_LESS_V3` removed and its 400 MHz clock selected; this is untested.
