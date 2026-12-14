#pragma once
#include <stdint.h>
void speaker_init(int sample_rate);
void speaker_play(const int16_t *pcm, int n); // blocks while the I2S queue is full
