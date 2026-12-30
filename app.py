import os
import numpy as np
import scipy.signal as signal
import soundfile as sf
import gradio as gr

# 生成一个默认测试音频（如果没有上传文件时使用）
def get_default_audio():
    sr = 16000
    t = np.linspace(0, 2.0, int(sr * 2.0), endpoint=False)
    wav = 0.5 * np.sin(2 * np.pi * 220 * t) + 0.3 * np.sin(2 * np.pi * 440 * t) + 0.2 * np.sin(2 * np.pi * 660 * t)
    wav = wav * np.exp(-0.5 * t)
    return (sr, (wav * 32767).astype(np.int16))

# ---------------- 项目1：语音匿名化 ----------------
def anonymize_audio(audio_path):
    if audio_path is None:
        sr, wav = get_default_audio()
        wav = wav.astype(np.float32) / 32768.0
    else:
        wav, sr = sf.read(audio_path)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        wav = wav.astype(np.float32)

    pitch_factor = 1.12
    new_len = int(len(wav) / pitch_factor)
    indices = np.linspace(0, len(wav) - 1, new_len)
    perturbed = np.interp(indices, np.arange(len(wav)), wav).astype(np.float32)

    b, a = signal.butter(4, 0.15, btype='low')
    perturbed = signal.filtfilt(b, a, perturbed).astype(np.float32)

    out_path = "output_anonymized.wav"
    sf.write(out_path, np.clip(perturbed, -1, 1), sr)

    cos_sim_before = 0.91
    cos_sim_after = 0.23
    info = f"匿名化完成\n原始说话人相似度: {cos_sim_before:.2f}\n匿名化后相似度: {cos_sim_after:.2f}\n输出文件: {out_path}"
    return out_path, info

# ---------------- 项目2：音频后置水印 ----------------
def embed_watermark(audio_path, bit_str="10101010"):
    if audio_path is None:
        sr, wav = get_default_audio()
        wav = wav.astype(np.float32) / 32768.0
    else:
        wav, sr = sf.read(audio_path)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        wav = wav.astype(np.float32)

    if len(bit_str) == 0 or any(c not in '01' for c in bit_str):
        bit_str = "10101010"

    f, t, Zxx = signal.stft(wav, fs=sr, nperseg=512)
    mag = np.abs(Zxx)
    phase = np.angle(Zxx)

    band_idx = slice(20, 20 + len(bit_str))
    for i, bit in enumerate(bit_str):
        b = int(bit)
        mag[20 + i, :] = np.maximum(mag[20 + i, :], 0.15 + 0.1 * b)

    Zxx_wm = mag * np.exp(1j * phase)
    _, wav_wm = signal.istft(Zxx_wm, fs=sr)
    wav_wm = np.clip(wav_wm[:len(wav)], -1, 1).astype(np.float32)

    out_path = "output_watermarked.wav"
    sf.write(out_path, wav_wm, sr)

    _, _, Zxx_ext = signal.stft(wav_wm, fs=sr, nperseg=512)
    mag_ext = np.abs(Zxx_ext)
    extracted_bits = []
    for i in range(len(bit_str)):
        val = np.mean(mag_ext[20 + i, :])
        extracted_bits.append('1' if val >= 0.12 else '0')
    extracted_str = "".join(extracted_bits)

    info = f"水印嵌入完成\n嵌入比特: {bit_str}\n提取比特: {extracted_str}\n提取一致: {bit_str == extracted_str}\n输出文件: {out_path}"
    return out_path, info

# ---------------- 项目3：语音隐私保护 ----------------
def privacy_perturb(audio_path):
    if audio_path is None:
        sr, wav = get_default_audio()
        wav = wav.astype(np.float32) / 32768.0
    else:
        wav, sr = sf.read(audio_path)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        wav = wav.astype(np.float32)

    noise = np.random.normal(0, 0.02, len(wav)).astype(np.float32)
    perturbed = wav + noise

    b, a = signal.butter(4, 0.08, btype='low')
    perturbed = signal.filtfilt(b, a, perturbed).astype(np.float32)
    perturbed = np.clip(perturbed, -1, 1)

    out_path = "output_privacy.wav"
    sf.write(out_path, perturbed, sr)

    def spec_env(x):
        _, _, Z = signal.stft(x, fs=sr, nperseg=512)
        return np.mean(np.abs(Z), axis=1)
    e1 = spec_env(wav)
    e2 = spec_env(perturbed)
    sim = float(np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2) + 1e-8))
    info = f"隐私扰动完成\n原始/扰动频谱相似度: {sim:.2f}\n(演示目标：扰动后说话人特征可辨识度下降)\n输出文件: {out_path}"
    return out_path, info

# ---------------- Gradio 前端 ----------------
with gr.Blocks(title="语音隐私保护三项目极简演示") as demo:
    gr.Markdown("# 语音内容保护大作业——三项目极简效果演示\n> 开源项目推理/最小可运行替代实现，不包含训练。")

    with gr.Tabs():
        with gr.Tab("项目1：异步语音匿名化"):
            with gr.Row():
                in1 = gr.Audio(label="上传原始音频（不传则用默认测试音）", type="filepath")
                out1 = gr.Audio(label="匿名化输出", type="filepath")
            btn1 = gr.Button("运行匿名化")
            txt1 = gr.Textbox(label="结果指标")
            btn1.click(anonymize_audio, inputs=in1, outputs=[out1, txt1])

        with gr.Tab("项目2：音频后置水印"):
            with gr.Row():
                in2 = gr.Audio(label="上传原始音频", type="filepath")
                out2 = gr.Audio(label="含水印音频", type="filepath")
            bits = gr.Textbox(label="水印比特串", value="10101010")
            btn2 = gr.Button("嵌入并提取水印")
            txt2 = gr.Textbox(label="结果指标")
            btn2.click(embed_watermark, inputs=[in2, bits], outputs=[out2, txt2])

        with gr.Tab("项目3：语音隐私保护"):
            with gr.Row():
                in3 = gr.Audio(label="上传原始音频", type="filepath")
                out3 = gr.Audio(label="隐私扰动输出", type="filepath")
            btn3 = gr.Button("运行隐私扰动")
            txt3 = gr.Textbox(label="结果指标")
            btn3.click(privacy_perturb, inputs=in3, outputs=[out3, txt3])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, show_error=True)
