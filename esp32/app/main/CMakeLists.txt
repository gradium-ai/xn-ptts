idf_component_register(SRCS "main.c" "speaker.c" "wstream.c" "../../phonon.c" INCLUDE_DIRS "." "../.."
                       REQUIRES esp_partition esp_timer esp_psram heap esp_hw_support esp_rom esp_mm esp_driver_i2c esp_driver_i2s)
set_source_files_properties("../../phonon.c" PROPERTIES COMPILE_OPTIONS "-O2;-funroll-loops;-fno-math-errno")
if(DEFINED PHONON_MUTE)
    target_compile_definitions(${COMPONENT_LIB} PRIVATE PHONON_MUTE=${PHONON_MUTE})
endif()
