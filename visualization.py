import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy import signal
import os
import yaml
import sys

def load_config(path: str = "config.yaml"):
    """Load input/output filenames from config.yaml"""
    cfg = {
        "save_input": "input.wav",
        "save_output": "output.wav",
    }
    try:
        with open(path, "r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}
            cfg.update(loaded)
    except FileNotFoundError:
        print(f"Warning: {path} not found, using default filenames.")
    return cfg

def plot_comparison(input_file, output_file, cfg=None):
    if cfg is None:
        cfg = {}
        
    if not os.path.exists(input_file):
        print(f"Error: Input file '{input_file}' not found.")
        return
    if not os.path.exists(output_file):
        print(f"Error: Output file '{output_file}' not found.")
        return

    # 1. 读取音频文件
    try:
        sr_in, data_in = wavfile.read(input_file)
        sr_out, data_out = wavfile.read(output_file)
    except Exception as e:
        print(f"Error reading WAV files: {e}")
        return

    # 归一化到 -1.0 到 1.0 (如果它是 int16 类型)
    if data_in.dtype == np.int16:
        data_in = data_in / 32768.0
    if data_out.dtype == np.int16:
        data_out = data_out / 32768.0

    # 确保长度一致 (截取最短的)
    min_len = min(len(data_in), len(data_out))
    if min_len == 0:
        print("Error: Audio file is empty.")
        return
        
    data_in = data_in[:min_len]
    data_out = data_out[:min_len]
    
    # 创建时间轴
    time_axis = np.arange(min_len) / sr_in

    # --- 开始绘图 ---
    # 改为 4 行 2 列，以容纳所有图表
    fig, axs = plt.subplots(4, 2, figsize=(14, 16), constrained_layout=True)
    fig.suptitle('DSP Noise Suppression Results: Before vs After (Aggressive Mode)', fontsize=16)

    # 1. 时域波形对比 (Time Domain Waveform)
    # 为了更明显，统一Y轴范围
    y_max = max(np.max(np.abs(data_in)), np.max(np.abs(data_out))) * 1.1
    if y_max == 0: y_max = 1.0
    
    axs[0, 0].plot(time_axis, data_in, color='tab:red', alpha=0.8, linewidth=0.8)
    axs[0, 0].set_title('Original Signal (Time Domain)')
    axs[0, 0].set_ylabel('Amplitude')
    axs[0, 0].set_ylim(-y_max, y_max)
    axs[0, 0].grid(True, alpha=0.3)

    axs[0, 1].plot(time_axis, data_out, color='tab:green', alpha=0.8, linewidth=0.8)
    axs[0, 1].set_title('Processed Signal (Time Domain)')
    axs[0, 1].set_ylim(-y_max, y_max)
    axs[0, 1].grid(True, alpha=0.3)

    # 2. 声谱图对比 (Spectrogram) - 改用 dB 标度
    # 计算差异谱 (Removed Noise)
    # 为了防止长度不一致，再次截断
    min_len = min(len(data_in), len(data_out))
    noise_removed = data_in[:min_len] - data_out[:min_len]

    try:
        # Original
        Pxx, freqs, bins, im1 = axs[1, 0].specgram(data_in, NFFT=1024, Fs=sr_in, noverlap=512, cmap='magma', mode='magnitude', scale='dB')
        axs[1, 0].set_title('Original Spectrogram (dB)')
        axs[1, 0].set_ylabel('Frequency (Hz)')

        # Processed
        Pxx, freqs, bins, im2 = axs[1, 1].specgram(data_out, NFFT=1024, Fs=sr_in, noverlap=512, cmap='magma', mode='magnitude', scale='dB')
        axs[1, 1].set_title('Processed Spectrogram (dB)')
        axs[1, 1].set_ylabel('Frequency (Hz)')

    except Exception as e:
        print(f"Warning: Could not plot spectrogram (file too short?): {e}")

    # 3. 移除噪音图谱 (Difference Spectrogram)
    try:
        Pxx, freqs, bins, im3 = axs[2, 0].specgram(noise_removed, NFFT=1024, Fs=sr_in, noverlap=512, cmap='cividis', mode='magnitude', scale='dB')
        axs[2, 0].set_title('Removed Noise Spectrogram (Input - Output)')
        axs[2, 0].set_ylabel('Frequency (Hz)')
        axs[2, 0].set_xlabel('Time (s)')
    except Exception as e:
        axs[2, 0].text(0.5, 0.5, "Could not plot diff spectrogram", ha='center')

    # 统计信息放在第3行右侧
    axs[2, 1].axis('off')
    
    # 4. 恢复功率谱密度 (PSD) - 放在第4行，合并展示
    try:
        f_in, Pxx_den_in = signal.welch(data_in, sr_in, nperseg=1024)
        f_out, Pxx_den_out = signal.welch(data_out, sr_out, nperseg=1024)
        f_rem, Pxx_den_rem = signal.welch(noise_removed, sr_in, nperseg=1024)

        # 4.1 PSD 原始 vs 处理后
        axs[3, 0].semilogy(f_in, Pxx_den_in, label='Original', color='tab:red', alpha=0.7)
        axs[3, 0].semilogy(f_out, Pxx_den_out, label='Processed', color='tab:green', alpha=0.7)
        axs[3, 0].set_title('Power Spectral Density (PSD)')
        axs[3, 0].set_xlabel('Frequency (Hz)')
        axs[3, 0].set_ylabel('PSD (V**2/Hz)')
        axs[3, 0].legend()
        axs[3, 0].set_xlim(0, 8000)
        axs[3, 0].grid(True, alpha=0.3)

        # 4.2 PSD 被移除的噪音 (可选展示，或者留白)
        axs[3, 1].semilogy(f_rem, Pxx_den_rem, label='Removed Noise', color='tab:blue', alpha=0.7)
        axs[3, 1].set_title('Removed Noise PSD')
        axs[3, 1].set_xlabel('Frequency (Hz)')
        axs[3, 1].set_ylabel('PSD (V**2/Hz)')
        axs[3, 1].legend()
        axs[3, 1].set_xlim(0, 8000)
        axs[3, 1].grid(True, alpha=0.3)

    except Exception as e:
        print(f"Warning: Could not plot PSD: {e}")

    # 右下角写一些统计数据 (移动到 2,1)
    rms_in = np.sqrt(np.mean(data_in**2))
    rms_out = np.sqrt(np.mean(data_out**2))
    # 避免除以0
    if rms_out < 1e-9: rms_out = 1e-9
    
    snr_gain = 10 * np.log10(rms_in / rms_out) # 这是一个粗略的能量比
    
    # 计算底噪衰减 (估算最安静的 10% 片段的 RMS 变化)
    frame_size = int(sr_in * 0.02)
    num_frames = len(data_in) // frame_size
    if num_frames > 10:
        rms_frames_in = [np.sqrt(np.mean(data_in[i*frame_size:(i+1)*frame_size]**2)) for i in range(num_frames)]
        rms_frames_out = [np.sqrt(np.mean(data_out[i*frame_size:(i+1)*frame_size]**2)) for i in range(num_frames)]
        
        noise_floor_in = np.mean(sorted(rms_frames_in)[:max(1, int(num_frames*0.1))])
        noise_floor_out = np.mean(sorted(rms_frames_out)[:max(1, int(num_frames*0.1))])
        
        noise_reduction_db = 20 * np.log10(noise_floor_in / (noise_floor_out + 1e-9))
    else:
        noise_reduction_db = 0.0

    beta = cfg.get("noise_beta", "N/A")
    floor = cfg.get("noise_floor", "N/A")
    highpass = cfg.get("highpass_hz", "N/A")

    text_str = (
        f"Statistics (Aggressive):\n\n"
        f"Original RMS: {rms_in:.4f}\n"
        f"Processed RMS: {rms_out:.4f}\n\n"
        f"Total Energy Reduction: {snr_gain:.2f} dB\n"
        f"Background Noise Reduction: {noise_reduction_db:.2f} dB\n\n"
        f"Settings:\n"
        f"- Beta: {beta}\n"
        f"- Noise Floor: {floor}\n"
        f"- Highpass: {highpass} Hz"
    )
    axs[2, 1].text(0.1, 0.5, text_str, fontsize=13, va='center', bbox=dict(facecolor='white', alpha=0.8))

    # 保存图片
    save_path = "result.png"
    print(f"Saving plot to {save_path} (300 DPI)...")
    plt.savefig(save_path, dpi=300)
    print("Done.")

    print("Displaying plot...")
    plt.show()

if __name__ == "__main__":
    # 始终读取 config.yaml 以获取参数设置
    cfg = load_config()

    # 优先使用命令行参数
    if len(sys.argv) >= 3:
        in_file = sys.argv[1]
        out_file = sys.argv[2]
        print(f"Using files from CLI args: {in_file}, {out_file}")
    else:
        in_file = cfg.get("save_input")
        out_file = cfg.get("save_output")
        
        if not in_file or not out_file:
            print("Error: 'save_input' or 'save_output' not defined in config.yaml and not provided via CLI.")
            sys.exit(1)
            
        print(f"Using files from config.yaml: {in_file}, {out_file}")
        
    plot_comparison(in_file, out_file, cfg)
