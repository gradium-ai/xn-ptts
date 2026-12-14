// The speaker: an ES8311 codec on I2S with an amplifier, wired as on Waveshare's
// ESP32-P4-WIFI6-Touch-LCD-3.5. Another board needs its own pins here.
#include "driver/i2c_master.h"
#include "driver/i2s_std.h"
#include "esp_check.h"
#include "esp_codec_dev.h"
#include "esp_codec_dev_defaults.h"
#include "speaker.h"

#define I2C_SDA 7
#define I2C_SCL 8
#define I2S_MCLK 13
#define I2S_BCLK 12
#define I2S_WS 10
#define I2S_DOUT 9
#define PA_ENABLE 53 // the amplifier

static esp_codec_dev_handle_t spk;

void speaker_init(int sample_rate) {
    i2c_master_bus_handle_t i2c;
    i2c_master_bus_config_t ic = { .i2c_port = 0, .sda_io_num = I2C_SDA, .scl_io_num = I2C_SCL, .clk_source = I2C_CLK_SRC_DEFAULT,
                                   .glitch_ignore_cnt = 7, .flags.enable_internal_pullup = true };
    ESP_ERROR_CHECK(i2c_new_master_bus(&ic, &i2c));
    i2s_chan_config_t cc = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
    cc.auto_clear = true; // silence, not old samples, if the model falls behind
    cc.dma_desc_num = 8; cc.dma_frame_num = 240; // 80 ms queued
    i2s_chan_handle_t tx;
    ESP_ERROR_CHECK(i2s_new_channel(&cc, &tx, NULL));
    i2s_std_config_t sc = {
        .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(sample_rate),
        .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_MONO),
        .gpio_cfg = { .mclk = I2S_MCLK, .bclk = I2S_BCLK, .ws = I2S_WS, .dout = I2S_DOUT, .din = -1 },
    };
    ESP_ERROR_CHECK(i2s_channel_init_std_mode(tx, &sc));
    ESP_ERROR_CHECK(i2s_channel_enable(tx));
    audio_codec_i2s_cfg_t dc = { .port = I2S_NUM_0, .tx_handle = tx };
    const audio_codec_data_if_t *data_if = audio_codec_new_i2s_data(&dc);
    audio_codec_i2c_cfg_t ctl = { .port = 0, .addr = ES8311_CODEC_DEFAULT_ADDR, .bus_handle = i2c };
    const audio_codec_ctrl_if_t *ctrl_if = audio_codec_new_i2c_ctrl(&ctl);
    const audio_codec_gpio_if_t *gpio_if = audio_codec_new_gpio();
    es8311_codec_cfg_t ec = { .ctrl_if = ctrl_if, .gpio_if = gpio_if, .codec_mode = ESP_CODEC_DEV_WORK_MODE_DAC, .pa_pin = PA_ENABLE,
                              .pa_reverted = false, .master_mode = false, .use_mclk = true, .hw_gain = { .pa_voltage = 5.0, .codec_dac_voltage = 3.3 } };
    const audio_codec_if_t *es = es8311_codec_new(&ec);
    esp_codec_dev_cfg_t dv = { .dev_type = ESP_CODEC_DEV_TYPE_OUT, .codec_if = es, .data_if = data_if };
    spk = esp_codec_dev_new(&dv);
    esp_codec_dev_set_out_vol(spk, 75);
    esp_codec_dev_sample_info_t fs = { .bits_per_sample = 16, .channel = 1, .sample_rate = sample_rate };
    ESP_ERROR_CHECK(esp_codec_dev_open(spk, &fs));
}

void speaker_play(const int16_t *pcm, int n) { esp_codec_dev_write(spk, (void *)pcm, n * 2); }
