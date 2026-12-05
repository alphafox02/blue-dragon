// Copyright 2025-2026 CEMAXECUTER LLC

mod burst_file;
mod pipeline;
mod rx_clock;

use clap::Parser;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[derive(Parser, Debug)]
#[command(name = "blue-dragon")]
#[command(about = "Wideband BLE/Classic BT passive sniffer")]
struct Cli {
    /// Live capture mode
    #[arg(short = 'l', long, alias = "capture")]
    live: bool,

    /// IQ file input (for offline processing)
    #[arg(short = 'f', long)]
    file: Option<PathBuf>,

    /// Replay a compact channelized burst capture
    #[arg(long, value_name = "FILE")]
    burst_file: Option<PathBuf>,

    /// SDR interface (e.g., usrp-B210-SERIAL)
    #[arg(short = 'i', long, alias = "extcap-interface")]
    interface: Option<String>,

    /// Sample format for file input: ci8, ci16, cf32
    #[arg(long, default_value = "ci16")]
    format: String,

    /// Sample rate for file input (Hz, e.g. 100000000 for 100 Msps).
    /// Overrides -C when used with -f. Accepts Hz or Msps with 'M' suffix (e.g. 100M).
    #[arg(long)]
    sample_rate: Option<String>,

    /// Center frequency in MHz
    #[arg(short = 'c', long, default_value = "2441")]
    center_freq: u32,

    /// Number of channels (bandwidth = channels * 1 MHz)
    #[arg(short = 'C', long, default_value = "40")]
    channels: usize,

    /// All channels: -c 2441 + -C 96 (or -C 92 on Aaronia) for full BLE band
    #[arg(short = 'a', long = "all-channels")]
    all_channels: bool,

    /// PCAP output file or FIFO
    #[arg(short = 'w', long, alias = "fifo")]
    write: Option<PathBuf>,

    /// Record channelized IQ bursts for deterministic replay
    #[arg(long, value_name = "FILE")]
    write_bursts: Option<PathBuf>,

    /// Maximum compact burst capture size in MiB (0 disables the limit)
    #[arg(long, default_value_t = 512)]
    burst_limit_mb: u64,

    /// Enable CRC checking
    #[arg(long)]
    check_crc: bool,

    /// Known Classic Bluetooth address used as trusted LAP/UAP ground truth
    #[arg(long, value_name = "BD_ADDR")]
    classic_address: Vec<String>,

    /// SDR gain in dB
    #[arg(short = 'g', long, default_value = "60", allow_hyphen_values = true)]
    gain: f64,

    /// Squelch threshold in dB
    #[arg(short = 's', long, default_value = "-45", allow_hyphen_values = true)]
    squelch: f32,

    /// HackRF LNA gain (dB)
    #[arg(long, default_value = "40")]
    hackrf_lna: u32,

    /// HackRF VGA gain (dB)
    #[arg(long, default_value = "20")]
    hackrf_vga: u32,

    /// Sidekiq: enable AD9361 AGC instead of the -g gain index.
    /// Default is manual gain (use -g as a gain index, 0..N).
    #[arg(long)]
    sidekiq_agc: bool,

    /// SoapySDR: enable hardware AGC instead of the -g gain value.
    /// Default is manual gain (disables AGC before applying -g).
    #[arg(long)]
    soapy_agc: bool,

    /// Sidekiq: disable FPGA DC offset correction (on by default).
    /// Use for A/B comparison; normal operation should leave it on.
    #[arg(long)]
    sidekiq_no_dc: bool,

    /// Sidekiq: enable the card's FPGA-based GPSDO at open. Only meaningful
    /// on cards with an integrated GPS receiver (e.g. Stretch / m.2-2280)
    /// with a GPS antenna connected. Without lock, the card falls back to
    /// its TCVCXO automatically.
    #[arg(long)]
    sidekiq_gpsdo: bool,

    /// ESP32-S3: load the eSpDR firmware into the RAM of boards that are not
    /// running it or run an older revision (nothing is written to flash; a
    /// power cycle restores a board)
    #[arg(long)]
    espdr_load: bool,

    /// ESP32-S3: firmware image for --espdr-load (default:
    /// /usr/share/espdr/iq-source.bin, then /usr/local/share/espdr/iq-source.bin)
    #[arg(long, value_name = "PATH")]
    espdr_image: Option<std::path::PathBuf>,

    /// SDR antenna/RX port (e.g. RX2, TX/RX for USRP; RX1, RX2 for bladeRF)
    #[arg(long)]
    antenna: Option<String>,

    /// ZMQ endpoint (sensor connects PUB, e.g. tcp://collector:5555)
    #[arg(short = 'Z', long)]
    zmq: Option<String>,

    /// CurveZMQ keyfile for encryption
    #[arg(long)]
    zmq_curve_key: Option<String>,

    /// Sensor identifier for ZMQ/C2
    #[arg(long)]
    sensor_id: Option<String>,

    /// Enable gpsd GPS tagging
    #[arg(long)]
    gpsd: bool,

    /// Enable HCI GATT probing (opt-in active queries via system Bluetooth adapter)
    #[arg(long)]
    hci: bool,

    /// Enable HCI LE active scanning to enrich device data (name, manufacturer,
    /// services) via the system Bluetooth adapter. Complementary to --hci GATT.
    #[arg(long)]
    active_scan: bool,

    /// Verbose output
    #[arg(short = 'v', long)]
    verbose: bool,

    /// Print statistics
    #[arg(long)]
    stats: bool,

    /// Enable continuous LE Coded PHY (Long Range) scan on advertising channels.
    /// Captures samples on channels 37/38/39 regardless of squelch, catching
    /// weak coded signals that don't trigger normal burst detection.
    /// Without this flag, coded decoding still runs on squelch-triggered bursts.
    #[arg(long)]
    coded_scan: bool,

    /// Disable GPU acceleration (use CPU-only PFB+FFT)
    #[arg(long)]
    no_gpu: bool,

    /// List available SDR interfaces
    #[arg(long)]
    list: bool,

    // -- Wireshark extcap args --

    /// Aaronia decimation factor: 1=Full (default), 2=halfband (DC-notch),
    /// 4, 8, ... 512. Higher values double the device clock for the same
    /// effective rate, giving sharper antialiasing and a hardware DC notch
    /// at the price of more USB throughput before decimation.
    #[arg(long, default_value = "1")]
    aaronia_decim: u32,

    /// Wireshark extcap: list interfaces
    #[arg(long)]
    extcap_interfaces: bool,

    /// Wireshark extcap: list DLTs
    #[arg(long)]
    extcap_dlts: bool,

    /// Wireshark extcap: show config
    #[arg(long)]
    extcap_config: bool,

    /// Wireshark extcap: version (ignored)
    #[arg(long, hide = true)]
    extcap_version: Option<String>,

    /// Install as Wireshark extcap plugin
    #[arg(long)]
    install: bool,
}

fn print_extcap_interfaces() {
    println!("extcap {{version=1.0}}");
    #[cfg(feature = "usrp")]
    {
        if let Ok(devices) = bd_sdr::usrp::list_devices() {
            for dev in &devices {
                let supported = if dev.device_type == "b200" { "" } else { " (unsupported)" };
                println!(
                    "interface {{value=usrp-{}-{}}}{{display=Blue Dragon USRP {}{}}}",
                    dev.product, dev.serial, dev.serial, supported
                );
            }
        }
    }
    #[cfg(feature = "hackrf")]
    {
        if let Ok(devices) = bd_sdr::hackrf::list_devices() {
            for dev in &devices {
                println!(
                    "interface {{value=hackrf-{}}}{{display=Blue Dragon HackRF {}}}",
                    dev.serial, dev.serial
                );
            }
        }
    }
    #[cfg(feature = "bladerf")]
    {
        if let Ok(devices) = bd_sdr::bladerf::list_devices() {
            for dev in &devices {
                println!(
                    "interface {{value=bladerf{}}}{{display=Blue Dragon bladeRF {}}}",
                    dev.instance, dev.serial
                );
            }
        }
    }
    #[cfg(feature = "soapysdr")]
    {
        if let Ok(devices) = bd_sdr::soapysdr::list_devices() {
            for dev in &devices {
                println!(
                    "interface {{value=soapy-{}}}{{display=Blue Dragon SoapySDR {} ({})}}",
                    dev.index, dev.index, dev.driver
                );
            }
        }
    }
    #[cfg(feature = "aaronia")]
    {
        if let Ok(devices) = bd_sdr::aaronia::list_devices() {
            for dev in &devices {
                println!(
                    "interface {{value=aaronia-{}}}{{display=Blue Dragon Aaronia Spectran V6 {}}}",
                    dev.serial, dev.serial
                );
            }
        }
    }
    #[cfg(feature = "rfnm")]
    {
        if let Ok(devices) = bd_sdr::rfnm::list_devices() {
            for dev in &devices {
                println!(
                    "interface {{value=rfnm-{}}}{{display=Blue Dragon RFNM {}}}",
                    dev.serial, dev.board_name
                );
            }
        }
    }
    #[cfg(feature = "sidekiq")]
    {
        if let Ok(devices) = bd_sdr::sidekiq::list_devices() {
            for dev in &devices {
                println!(
                    "interface {{value=sidekiq-{}}}{{display=Blue Dragon Sidekiq {}}}",
                    dev.serial, dev.serial
                );
            }
        }
    }
}

fn parse_classic_address(value: &str) -> Result<(u32, u8), String> {
    let bytes: Vec<u8> = value
        .split(':')
        .map(|part| u8::from_str_radix(part, 16))
        .collect::<Result<_, _>>()
        .map_err(|_| format!("invalid Classic address: {}", value))?;
    if bytes.len() != 6 {
        return Err(format!("invalid Classic address: {}", value));
    }
    let uap = bytes[2];
    let lap = ((bytes[3] as u32) << 16) | ((bytes[4] as u32) << 8) | bytes[5] as u32;
    Ok((lap, uap))
}

fn print_extcap_dlts() {
    println!("dlt {{number=192}}{{name=DLT_PPI}}{{display=PPI (BLE + Classic BT + GPS)}}");
}

fn print_extcap_config() {
    println!("arg {{number=0}}{{call=--channels}}{{display=Channels}}{{tooltip=Number of channels to capture}}{{type=selector}}");
    for i in (4..64).step_by(4) {
        println!("value {{arg=0}}{{value={}}}{{display={}}}{{default=false}}", i, i);
    }
    println!("value {{arg=0}}{{value=96}}{{display=96}}{{default=true}}");
    println!("arg {{number=1}}{{call=--center-freq}}{{display=Center Frequency}}{{tooltip=Center frequency to capture on}}{{type=integer}}{{range=2400,2480}}{{default=2441}}");
    println!("arg {{number=2}}{{call=--gpsd}}{{display=GPS Tagging}}{{tooltip=Tag packets with GPS coordinates from gpsd}}{{type=boolflag}}{{default=false}}");
    println!("arg {{number=3}}{{call=--check-crc}}{{display=CRC Validation}}{{tooltip=Enable BLE CRC-24 validation}}{{type=boolflag}}{{default=true}}");
}

fn install_extcap() {
    let home = std::env::var("HOME").unwrap_or_else(|_| {
        eprintln!("error: $HOME not set");
        std::process::exit(1);
    });

    // Wireshark 4.2+ uses ~/.local/lib/wireshark/extcap/
    // Older versions use ~/.config/wireshark/extcap/
    // Detect via tshark, fall back to the modern path.
    let extcap_dir = std::process::Command::new("tshark")
        .args(["-G", "folders"])
        .output()
        .ok()
        .and_then(|out| {
            String::from_utf8(out.stdout).ok().and_then(|s| {
                s.lines()
                    .find(|l| l.starts_with("Personal Extcap path:"))
                    .map(|l| l.split('\t').last().unwrap_or("").trim().to_string())
            })
        })
        .filter(|p| !p.is_empty())
        .unwrap_or_else(|| format!("{}/.local/lib/wireshark/extcap", home));

    std::fs::create_dir_all(&extcap_dir).unwrap_or_else(|e| {
        eprintln!("error creating {}: {}", extcap_dir, e);
        std::process::exit(1);
    });

    let exe = std::env::current_exe().unwrap_or_else(|e| {
        eprintln!("error getting executable path: {}", e);
        std::process::exit(1);
    });

    let link_path = format!("{}/blue-dragon", extcap_dir);

    // Remove existing symlink if present
    let _ = std::fs::remove_file(&link_path);

    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&exe, &link_path).unwrap_or_else(|e| {
            eprintln!("error creating symlink: {}", e);
            std::process::exit(1);
        });
    }

    eprintln!("Blue Dragon installed to Wireshark extcap directory");
    eprintln!("  {} -> {}", link_path, exe.display());
}

fn main() {
    env_logger::init();
    let cli = Cli::parse();

    // Handle extcap commands first (Wireshark integration)
    if cli.extcap_interfaces {
        print_extcap_interfaces();
        return;
    }
    if cli.extcap_dlts {
        print_extcap_dlts();
        return;
    }
    if cli.extcap_config {
        print_extcap_config();
        return;
    }
    if cli.install {
        install_extcap();
        return;
    }

    if cli.list {
        let mut found = 0;
        #[cfg(feature = "usrp")]
        {
            match bd_sdr::usrp::list_devices() {
                Ok(devices) => {
                    for dev in &devices {
                        eprintln!("  usrp-{}-{} (type={})", dev.product, dev.serial, dev.device_type);
                        found += 1;
                    }
                }
                Err(e) => eprintln!("error listing USRP devices: {}", e),
            }
        }
        #[cfg(feature = "hackrf")]
        {
            match bd_sdr::hackrf::list_devices() {
                Ok(devices) => {
                    for dev in &devices {
                        eprintln!("  hackrf-{}", dev.serial);
                        found += 1;
                    }
                }
                Err(e) => eprintln!("error listing HackRF devices: {}", e),
            }
        }
        #[cfg(feature = "bladerf")]
        {
            match bd_sdr::bladerf::list_devices() {
                Ok(devices) => {
                    for dev in &devices {
                        eprintln!("  bladerf{} (serial={})", dev.instance, dev.serial);
                        found += 1;
                    }
                }
                Err(e) => eprintln!("error listing bladeRF devices: {}", e),
            }
        }
        #[cfg(feature = "soapysdr")]
        {
            match bd_sdr::soapysdr::list_devices() {
                Ok(devices) => {
                    for dev in &devices {
                        eprintln!(
                            "  soapy-{} (driver={}, label={})",
                            dev.index, dev.driver, dev.label
                        );
                        found += 1;
                    }
                }
                Err(e) => eprintln!("error listing SoapySDR devices: {}", e),
            }
        }
        #[cfg(feature = "aaronia")]
        {
            match bd_sdr::aaronia::list_devices() {
                Ok(devices) => {
                    for dev in &devices {
                        let usb = if dev.superspeed { "USB3" } else { "USB2" };
                        eprintln!("  aaronia-{} ({})", dev.serial, usb);
                        found += 1;
                    }
                }
                Err(e) => eprintln!("error listing Aaronia devices: {}", e),
            }
        }
        #[cfg(feature = "rfnm")]
        {
            match bd_sdr::rfnm::list_devices() {
                Ok(devices) => {
                    for dev in &devices {
                        eprintln!("  rfnm-{} ({})", dev.serial, dev.board_name);
                        found += 1;
                    }
                }
                Err(e) => eprintln!("error listing RFNM devices: {}", e),
            }
        }
        #[cfg(feature = "sidekiq")]
        {
            match bd_sdr::sidekiq::list_devices() {
                Ok(devices) => {
                    for dev in &devices {
                        eprintln!("  sidekiq-{} (card={})", dev.serial, dev.card);
                        found += 1;
                    }
                }
                Err(e) => eprintln!("error listing Sidekiq devices: {}", e),
            }
        }
        if found == 0 {
            eprintln!("  (no SDR devices found)");
        }
        return;
    }

    let is_aaronia = cli.interface.as_deref().map_or(false, |i| i.starts_with("aaronia"));
    let (center_freq, mut channels) = if cli.all_channels {
        // Aaronia 92.16 MHz clock covers the full 78 MHz BLE band (2402-2480
        // MHz); -C 92 maps onto it cleanly while -C 96 has no clock within
        // the 3% tolerance gate. Other backends keep the historical -C 96.
        if is_aaronia {
            (2441u32, 92usize)
        } else {
            (2441u32, 96usize)
        }
    } else {
        (cli.center_freq, cli.channels)
    };
    // Aaronia receiver clocks at integer-MHz granularity: 46, 61, 77, 92,
    // 122, 184, 245. With Full decimation the user's -C N picks the matching
    // clock; with --aaronia-decim D > 1 the device runs at clock = -C * D
    // (halfband / quarterband paths) so the effective bandwidth -C is
    // achieved after digital decimation. Either way, channels snap to
    // whatever the chosen clock+decim actually delivers.
    if is_aaronia {
        const AARONIA_MHZ: &[usize] = &[46, 61, 77, 92, 122, 184, 245];
        let decim = cli.aaronia_decim as usize;
        if decim < 1 || !decim.is_power_of_two() {
            eprintln!("error: --aaronia-decim must be a power of two (1, 2, 4, ..., 512)");
            std::process::exit(1);
        }
        let target_clock = channels.saturating_mul(decim);
        let chosen_clock = AARONIA_MHZ.iter().find(|&&v| v >= target_clock).copied()
            .unwrap_or(*AARONIA_MHZ.last().unwrap());
        let effective = chosen_clock / decim;
        if effective != channels {
            eprintln!(
                "Aaronia: -C {} with --aaronia-decim {} → clock {} MHz, effective -C {}",
                channels, decim, chosen_clock, effective,
            );
            channels = effective;
        }
    }

    if cli.verbose {
        log::info!("blue-dragon starting");
        log::info!("center frequency: {} MHz", center_freq);
        log::info!("channels: {}", channels);
    }

    let classic_uaps: Vec<(u32, u8)> = cli
        .classic_address
        .iter()
        .map(|address| {
            parse_classic_address(address).unwrap_or_else(|e| {
                eprintln!("error: {}", e);
                std::process::exit(1);
            })
        })
        .collect();

    if let Some(ref burst_file) = cli.burst_file {
        if let Err(e) = pipeline::run_burst_file(
            burst_file,
            cli.write.as_deref(),
            cli.check_crc,
            cli.stats,
            &classic_uaps,
        ) {
            eprintln!("error: {}", e);
            std::process::exit(1);
        }
    } else if let Some(ref file) = cli.file {
        let format = match cli.format.as_str() {
            "ci8" => bd_sdr::file::SampleFormat::Ci8,
            "ci16" => bd_sdr::file::SampleFormat::Ci16,
            "cf32" => bd_sdr::file::SampleFormat::Cf32,
            other => {
                eprintln!("unknown sample format: {} (use ci8, ci16, or cf32)", other);
                std::process::exit(1);
            }
        };

        // --sample-rate overrides -C for file input: compute channels from rate
        let file_channels = if let Some(ref sr) = cli.sample_rate {
            let rate_hz: u64 = if let Some(mhz) = sr.strip_suffix('M').or_else(|| sr.strip_suffix('m')) {
                match mhz.parse::<f64>() {
                    Ok(m) => (m * 1_000_000.0) as u64,
                    Err(_) => {
                        eprintln!("invalid --sample-rate: {}", sr);
                        std::process::exit(1);
                    }
                }
            } else {
                match sr.parse::<u64>() {
                    Ok(hz) => hz,
                    Err(_) => {
                        eprintln!("invalid --sample-rate: {} (use Hz or e.g. 100M)", sr);
                        std::process::exit(1);
                    }
                }
            };
            let ch = (rate_hz / 1_000_000) as usize;
            if ch == 0 {
                eprintln!("--sample-rate too low: {} (minimum 1 MHz)", sr);
                std::process::exit(1);
            }
            if rate_hz % 1_000_000 != 0 {
                eprintln!("WARNING: sample rate {} Hz is not an exact multiple of 1 MHz; using {} channels ({}M of {:.3}M)",
                    rate_hz, ch, ch, rate_hz as f64 / 1_000_000.0);
            }
            eprintln!("file input: {} Msps -> {} channels, center {} MHz", rate_hz / 1_000_000, ch, center_freq);
            ch
        } else {
            channels
        };

        if let Err(e) = pipeline::run_file(
            file,
            format,
            center_freq,
            file_channels,
            cli.write.as_deref(),
            cli.write_bursts.as_deref(),
            cli.burst_limit_mb.saturating_mul(1024 * 1024),
            cli.check_crc,
            cli.squelch,
            cli.stats,
            &classic_uaps,
        ) {
            eprintln!("error: {}", e);
            std::process::exit(1);
        }
    } else if cli.live {
        let iface = cli.interface.as_deref().unwrap_or_else(|| {
            eprintln!("error: live mode requires -i <interface> (e.g., -i usrp-B210-SERIAL)");
            eprintln!("use --list to see available interfaces");
            std::process::exit(1);
        });

        // Set up Ctrl-C handler
        let running = Arc::new(AtomicBool::new(true));
        let r = running.clone();
        ctrlc::set_handler(move || {
            eprintln!("\ninterrupted, stopping...");
            r.store(false, Ordering::SeqCst);
        })
        .expect("failed to set Ctrl-C handler");

        let use_gpu = cfg!(feature = "gpu") && !cli.no_gpu;

        // Auto-generate sensor_id from hostname when using ZMQ but no explicit ID
        let sensor_id = cli.sensor_id.clone().or_else(|| {
            if cli.zmq.is_some() {
                std::fs::read_to_string("/etc/hostname")
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            } else {
                None
            }
        });

        if let Err(e) = pipeline::run_live(pipeline::LiveConfig {
            iface,
            center_freq_mhz: center_freq,
            num_channels: channels,
            gain: cli.gain,
            squelch_db: cli.squelch,
            hackrf_lna: cli.hackrf_lna,
            hackrf_vga: cli.hackrf_vga,
            sidekiq_agc: cli.sidekiq_agc,
            soapy_agc: cli.soapy_agc,
            sidekiq_dc_corr: !cli.sidekiq_no_dc,
            sidekiq_gpsdo: cli.sidekiq_gpsdo,
            espdr_load: cli.espdr_load,
            espdr_image: cli.espdr_image.as_deref(),
            antenna: cli.antenna.as_deref(),
            pcap_path: cli.write.as_deref(),
            burst_path: cli.write_bursts.as_deref(),
            burst_limit_bytes: cli.burst_limit_mb.saturating_mul(1024 * 1024),
            check_crc: cli.check_crc,
            print_stats: cli.stats,
            use_gpu,
            zmq_endpoint: cli.zmq.as_deref(),
            zmq_curve_keyfile: cli.zmq_curve_key.as_deref(),
            sensor_id: sensor_id.as_deref(),
            gpsd_enabled: cli.gpsd,
            hci_enabled: cli.hci,
            active_scan: cli.active_scan,
            coded_scan: cli.coded_scan,
            classic_uaps: &classic_uaps,
            aaronia_decim: cli.aaronia_decim,
            running,
        }) {
            eprintln!("error: {}", e);
            std::process::exit(1);
        }
    } else {
        eprintln!("no input specified. Use -f <file>, --burst-file <file>, or -l for live SDR.");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::parse_classic_address;

    #[test]
    fn classic_address_maps_uap_and_lap() {
        assert_eq!(
            parse_classic_address("10:20:30:40:50:60"),
            Ok((0x405060, 0x30))
        );
        assert_eq!(
            parse_classic_address("a0:b1:c2:d3:e4:f5"),
            Ok((0xD3E4F5, 0xC2))
        );
    }

    #[test]
    fn classic_address_rejects_malformed_values() {
        for value in ["10:20:30:40:50", "10:20:GG:40:50:60", "405060"] {
            assert!(parse_classic_address(value).is_err());
        }
    }
}
