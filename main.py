import argparse
import queue
import sys
import time
import yaml
import wave
import threading

import numpy as np
import sounddevice as sd

from dsp import NoiseSuppressor

def list_devices():
    print(sd.query_devices())

def parse_args():
    p = argparse.ArgumentParser(
        description="Real-time Active Noise Cancelling (mic noise suppression)"
    )
    p.add_argument("--samplerate", type=int, default=None, help="Sample rate (default: device default)")
    p.add_argument("--frame_ms", type=int, default=None, help="Frame length in ms (default from config)")
    p.add_argument("--calib_sec", type=float, default=None, help="Calibration seconds (default from config)")
    p.add_argument("--device_in", type=str, default=None, help="Input device name or 'default'")
    p.add_argument("--device_out", type=str, default=None, help="Output device name or 'default'")
    p.add_argument("--highpass", type=float, default=None, help="High-pass cutoff Hz (0 to disable)")
    p.add_argument("--output", type=str, default=None, help="Path to save denoised audio (e.g. out.wav)")
    p.add_argument("--config", type=str, default="config.yaml")
    p.add_argument("--list-devices", action="store_true", help="Print available devices and exit")
    return p.parse_args()

def load_config(path: str):
    cfg = {
        "samplerate": 16000,
        "frame_ms": 20,
        "calib_sec": 1.0,
        "highpass_hz": 80,
        "noise_beta": 1.0,
        "noise_floor": 0.02,
        "ema_alpha": 0.96,
        "gain_smooth": 0.8,
        "device_in": "default",
        "device_out": "default",
        "save_input": None,
        "save_output": None,
        "realtime_output": True,
    }
    try:
        with open(path, "r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}
            cfg.update(loaded)
    except FileNotFoundError:
        pass
    return cfg

def main():
    args = parse_args()
    if args.list_devices:
        list_devices()
        return

    cfg = load_config(args.config)

    # CLI overrides
    if args.samplerate is not None: cfg["samplerate"] = args.samplerate
    if args.frame_ms is not None:   cfg["frame_ms"] = args.frame_ms
    if args.calib_sec is not None:  cfg["calib_sec"] = args.calib_sec
    if args.highpass is not None:   cfg["highpass_hz"] = args.highpass
    if args.device_in is not None:  cfg["device_in"] = args.device_in
    if args.device_out is not None: cfg["device_out"] = args.device_out

    # Handle "default" device name
    if cfg["device_in"] == "default":
        cfg["device_in"] = None
    if cfg["device_out"] == "default":
        cfg["device_out"] = None

    sr = int(cfg["samplerate"])
    frame_ms = int(cfg["frame_ms"])

    ns = NoiseSuppressor(
        sr=sr,
        frame_ms=frame_ms,
        beta=cfg["noise_beta"],
        noise_floor=cfg["noise_floor"],
        ema_alpha=cfg["ema_alpha"],
        gain_smooth=cfg["gain_smooth"],
        highpass_hz=cfg["highpass_hz"],
    )

    hop = ns.hop
    q_out = queue.Queue(maxsize=8)
    
    # Setup recording queues
    q_rec_in = None
    q_rec_out = None
    
    rec_thread = None
    stop_rec_event = threading.Event()
    
    save_in_path = cfg.get("save_input")
    save_out_path = cfg.get("save_output")
    
    if save_in_path or save_out_path:
        if save_in_path:
            q_rec_in = queue.Queue()
        if save_out_path:
            q_rec_out = queue.Queue()
        
        def writer_thread_func():
            files = {}
            if save_in_path:
                files["in"] = wave.open(save_in_path, "wb")
            if save_out_path:
                files["out"] = wave.open(save_out_path, "wb")
            
            for f in files.values():
                f.setnchannels(1)
                f.setsampwidth(2) # 16-bit PCM
                f.setframerate(sr)
            
            while not stop_rec_event.is_set() or (q_rec_in and not q_rec_in.empty()) or (q_rec_out and not q_rec_out.empty()):
                # Process input queue
                if q_rec_in:
                    try:
                        while True:
                            data = q_rec_in.get_nowait()
                            pcm_data = (np.clip(data, -1.0, 1.0) * 32767).astype(np.int16)
                            files["in"].writeframes(pcm_data.tobytes())
                    except queue.Empty:
                        pass
                
                # Process output queue
                if q_rec_out:
                    try:
                        while True:
                            data = q_rec_out.get_nowait()
                            pcm_data = (np.clip(data, -1.0, 1.0) * 32767).astype(np.int16)
                            files["out"].writeframes(pcm_data.tobytes())
                    except queue.Empty:
                        pass
                
                # If stopped and queues are empty, break immediately
                if stop_rec_event.is_set() and (not q_rec_in or q_rec_in.empty()) and (not q_rec_out or q_rec_out.empty()):
                    break
                    
                time.sleep(0.01)

            for f in files.values():
                f.close()
                        
        rec_thread = threading.Thread(target=writer_thread_func)
        rec_thread.start()
        if save_in_path:
            print(f"• Recording input to {save_in_path}")
        if save_out_path:
            print(f"• Recording output to {save_out_path}")

    enable_playback = cfg.get("realtime_output", True)
    output_gain = float(cfg.get("output_gain", 1.0))

    def callback(indata, outdata, frames, time_info, status):
        if status:
            print(status, file=sys.stderr)
        # Make mono
        x = indata[:, 0].copy()
        # Ensure hop size
        if len(x) != hop:
            # Resample or pad (should not happen with blocksize=hop)
            x = x[:hop] if len(x) > hop else np.pad(x, (0, hop-len(x)))
        
        # Record input
        if q_rec_in is not None:
            q_rec_in.put(x.copy())

        y = ns.process(x)
        
        # Apply output gain
        if output_gain != 1.0:
            y = y * output_gain
            
        outdata[:, 0] = y
        if outdata.shape[1] > 1:
            outdata[:, 1] = y
        
        # Record output
        if q_rec_out is not None:
            q_rec_out.put(y.copy())
            
        # Mute playback if requested
        if not enable_playback:
            outdata.fill(0)

        # Non-critical monitoring
        try:
            q_out.put_nowait(float(np.sqrt(np.mean(y**2))))
        except queue.Full:
            pass

    print("• Devices:")
    try:
        default_sr = sd.query_devices(kind="input")["default_samplerate"]
        print("  Default input SR:", default_sr)
    except Exception:
        pass

    print(f"• Using SR={sr} Hz, frame={frame_ms} ms, hop={ns.hop} samples")

    # Determine output channels to avoid "Invalid number of channels" error
    in_ch = 1
    out_ch = 1
    try:
        if cfg["device_out"] is None:
            # Get default output device info
            dev_info = sd.query_devices(kind="output")
        else:
            dev_info = sd.query_devices(cfg["device_out"])
        out_ch = int(dev_info["max_output_channels"])
        # Ensure at least 1 channel
        if out_ch < 1: out_ch = 1
    except Exception as e:
        print(f"Warning: Could not query output device details: {e}")
        out_ch = 1

    print("• Calibrating noise… Speak as little as possible.")

    # Calibration stream - Input only
    with sd.InputStream(
        device=cfg["device_in"],
        samplerate=sr,
        blocksize=hop,
        dtype="float32",
        channels=in_ch,
    ) as stream:
        t_end = time.time() + float(cfg["calib_sec"])
        while time.time() < t_end:
            # read one hop from input
            inbuf, _ = stream.read(hop)
            ns.calibrate_noise(inbuf[:, 0])

    print("• Calibration done. Starting real-time suppression. Ctrl+C to stop.")

    with sd.Stream(
        device=(cfg["device_in"], cfg["device_out"]),
        samplerate=sr,
        blocksize=hop,
        dtype="float32",
        channels=(in_ch, out_ch),
        callback=callback,
    ):
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            print("\nStopping…")

    # Stop recording threads
    stop_rec_event.set()
    if rec_thread:
        rec_thread.join()

if __name__ == "__main__":
    main()
