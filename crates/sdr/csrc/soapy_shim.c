// Thin C shim for SoapySDR API calls.
// Direct Rust FFI to SoapySDR causes segfaults in readStream with the
// SoapyUHD module. Routing through C wrappers resolves the issue.

#include <SoapySDR/Device.h>
#include <stdbool.h>
#include <stddef.h>
#include <string.h>

SoapySDRDevice *soapy_shim_make(const char *args) {
    return SoapySDRDevice_makeStrArgs(args);
}

void soapy_shim_unmake(SoapySDRDevice *dev) {
    SoapySDRDevice_unmake(dev);
}

int soapy_shim_set_sample_rate(SoapySDRDevice *dev, double rate) {
    return SoapySDRDevice_setSampleRate(dev, SOAPY_SDR_RX, 0, rate);
}

int soapy_shim_set_frequency(SoapySDRDevice *dev, double freq) {
    return SoapySDRDevice_setFrequency(dev, SOAPY_SDR_RX, 0, freq, NULL);
}

int soapy_shim_set_gain(SoapySDRDevice *dev, double gain, bool agc) {
    if (SoapySDRDevice_hasGainMode(dev, SOAPY_SDR_RX, 0)) {
        if (agc) {
            return SoapySDRDevice_setGainMode(dev, SOAPY_SDR_RX, 0, true);
        }
        // Disable AGC before setting manual gain so drivers like SoapyMT7921,
        // SoapyRTLSDR, SoapySDRPlay3, and SoapyUHD don't ignore or override it.
        SoapySDRDevice_setGainMode(dev, SOAPY_SDR_RX, 0, false);
    }
    return SoapySDRDevice_setGain(dev, SOAPY_SDR_RX, 0, gain);
}

double soapy_shim_get_sample_rate(SoapySDRDevice *dev) {
    return SoapySDRDevice_getSampleRate(dev, SOAPY_SDR_RX, 0);
}

int soapy_shim_set_bandwidth(SoapySDRDevice *dev, double bw) {
    return SoapySDRDevice_setBandwidth(dev, SOAPY_SDR_RX, 0, bw);
}

SoapySDRStream *soapy_shim_setup_stream(SoapySDRDevice *dev, const char *format) {
    size_t chan = 0;
    return SoapySDRDevice_setupStream(dev, SOAPY_SDR_RX, format, &chan, 1, NULL);
}

int soapy_shim_activate(SoapySDRDevice *dev, SoapySDRStream *stream) {
    return SoapySDRDevice_activateStream(dev, stream, 0, 0, 0);
}

void soapy_shim_deactivate(SoapySDRDevice *dev, SoapySDRStream *stream) {
    SoapySDRDevice_deactivateStream(dev, stream, 0, 0);
}

void soapy_shim_close(SoapySDRDevice *dev, SoapySDRStream *stream) {
    SoapySDRDevice_closeStream(dev, stream);
}

size_t soapy_shim_get_mtu(SoapySDRDevice *dev, SoapySDRStream *stream) {
    return SoapySDRDevice_getStreamMTU(dev, stream);
}

int soapy_shim_read(SoapySDRDevice *dev, SoapySDRStream *stream,
                    void *buf, size_t num_samples) {
    void *buffs[] = { buf };
    int flags = 0;
    long long timeNs = 0;
    return SoapySDRDevice_readStream(dev, stream, buffs, num_samples,
                                     &flags, &timeNs, 100000);
}

// Query the native stream format's full-scale value.
// Only CS16 native formats (e.g. bladeRF SC16_Q11 -> 2048, MT7921 -> 8192,
// USRP int16 -> 32768) preserve their native scale when setupStream("CS16") is
// used; CS8/CF32 drivers (HackRF, RTL-SDR, Airspy) already scale CS16 to ±32768.
double soapy_shim_get_full_scale(SoapySDRDevice *dev) {
    double fullScale = 0;
    const char *fmt = SoapySDRDevice_getNativeStreamFormat(dev, SOAPY_SDR_RX, 0, &fullScale);
    return (fmt && strcmp(fmt, "CS16") == 0 && fullScale > 0.0) ? fullScale : 32768.0;
}

// Open device by enumeration index in a single enumerate() pass so multi-device
// setups (serial=, device=) open the exact selected device.
SoapySDRDevice *soapy_shim_open_index(size_t index, char *driver_out, size_t driver_len) {
    if (driver_out && driver_len > 0) {
        driver_out[0] = '\0';
    }
    size_t length = 0;
    SoapySDRKwargs *results = SoapySDRDevice_enumerate(NULL, &length);
    if (!results || length == 0) {
        if (results) {
            SoapySDRKwargsList_clear(results, length);
        }
        return NULL;
    }
    if (index >= length) {
        SoapySDRKwargsList_clear(results, length);
        return NULL;
    }
    if (driver_out && driver_len > 0) {
        for (size_t j = 0; j < results[index].size; j++) {
            if (strcmp(results[index].keys[j], "driver") == 0) {
                strncpy(driver_out, results[index].vals[j], driver_len - 1);
                driver_out[driver_len - 1] = '\0';
                break;
            }
        }
    }
    SoapySDRDevice *dev = SoapySDRDevice_make(&results[index]);
    SoapySDRKwargsList_clear(results, length);
    return dev;
}

// Enumerate: returns count, fills label/driver arrays
size_t soapy_shim_enumerate(char labels[][64], char drivers[][32], size_t max_devices) {
    size_t length = 0;
    SoapySDRKwargs *results = SoapySDRDevice_enumerate(NULL, &length);
    if (!results || length == 0) {
        if (results) {
            SoapySDRKwargsList_clear(results, length);
        }
        return 0;
    }
    size_t count = length > max_devices ? max_devices : length;

    for (size_t i = 0; i < count; i++) {
        labels[i][0] = '\0';
        drivers[i][0] = '\0';
        for (size_t j = 0; j < results[i].size; j++) {
            if (strcmp(results[i].keys[j], "label") == 0) {
                strncpy(labels[i], results[i].vals[j], 63);
                labels[i][63] = '\0';
            }
            if (strcmp(results[i].keys[j], "driver") == 0) {
                strncpy(drivers[i], results[i].vals[j], 31);
                drivers[i][31] = '\0';
            }
        }
    }

    SoapySDRKwargsList_clear(results, length);
    return count;
}
