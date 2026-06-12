import os
import io
import base64
import tempfile
import threading
from collections import defaultdict

import librosa
import librosa.display
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from flask import Flask, request, jsonify, render_template, send_from_directory
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
from werkzeug.utils import secure_filename

from pre_processing import clean_audio_signal
from extract_audio_features import get_features

from config import ANIMAL_SOUND_DIR, SR, ANIMAL_EMOJI
from database import get_db_connection, ensure_database_exists, get_db_stats
import indexer


app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024


def distance_to_similarity_pct(distance_value):
    return round(float(1.0 / (1.0 + distance_value)) * 100, 1)


def get_waveform_b64(y, sr, title="Waveform"):
    fig, ax = plt.subplots(figsize=(8, 2.5), facecolor='#0a0f1e')
    ax.set_facecolor('#0a0f1e')

    times = np.linspace(0, len(y) / sr, len(y))
    ax.plot(times, y, color='#6366f1', linewidth=0.8, alpha=0.9)
    ax.fill_between(times, y, alpha=0.3, color='#818cf8')

    ax.set_title(title, color='#e2e8f0', fontsize=11, pad=8)
    ax.set_xlabel("Time (s)", color='#94a3b8', fontsize=9)
    ax.set_ylabel("Amplitude", color='#94a3b8', fontsize=9)
    ax.tick_params(colors='#64748b', labelsize=8)

    for spine in ax.spines.values():
        spine.set_edgecolor('#1e293b')

    ax.grid(True, alpha=0.15, color='#334155')
    plt.tight_layout(pad=0.5)

    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight', facecolor='#0a0f1e')
    plt.close(fig)
    buf.seek(0)

    return base64.b64encode(buf.read()).decode('utf-8')


def get_spectrogram_b64(y, sr):
    fig, ax = plt.subplots(figsize=(8, 3), facecolor='#0a0f1e')
    ax.set_facecolor('#0a0f1e')

    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64)
    S_db = librosa.power_to_db(S, ref=np.max)

    img = librosa.display.specshow(
        S_db,
        sr=sr,
        x_axis='time',
        y_axis='mel',
        ax=ax,
        cmap='magma'
    )

    fig.colorbar(img, ax=ax, format='%+2.0f dB', label='dB')

    ax.set_title("Mel Spectrogram", color='#e2e8f0', fontsize=11, pad=8)
    ax.set_xlabel("Time (s)", color='#94a3b8', fontsize=9)
    ax.set_ylabel("Frequency (Hz)", color='#94a3b8', fontsize=9)
    ax.tick_params(colors='#64748b', labelsize=8)

    for spine in ax.spines.values():
        spine.set_edgecolor('#1e293b')

    plt.tight_layout(pad=0.5)

    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight', facecolor='#0a0f1e')
    plt.close(fig)
    buf.seek(0)

    return base64.b64encode(buf.read()).decode('utf-8')


def get_comparison_chart_b64(query_scaled, top_results_scaled, top_labels):
    feat_labels = (
        [f'M{i+1}' for i in range(13)] +
        [f'S{i+1}' for i in range(13)] +
        ['Cen_m', 'Cen_s', 'Rol_m', 'Rol_s', 'Bnd_m', 'Bnd_s', 'ZCR_m', 'ZCR_s']
    )

    fig, ax = plt.subplots(figsize=(14, 4.5), facecolor='#0a0f1e')
    ax.set_facecolor('#0a0f1e')

    x = np.arange(len(feat_labels))

    ax.plot(
        x,
        query_scaled,
        color='#6366f1',
        marker='o',
        linestyle='-',
        linewidth=2.5,
        markersize=5,
        label='Query',
        zorder=5
    )

    palette = ['#f43f5e', '#10b981', '#f59e0b', '#06b6d4', '#8b5cf6']
    markers = ['s', '^', 'D', 'v', 'P']

    for i, (vec, lbl) in enumerate(zip(top_results_scaled, top_labels)):
        emoji = ANIMAL_EMOJI.get(lbl, "")
        color = palette[i % len(palette)]
        marker = markers[i % len(markers)]

        ax.plot(
            x,
            vec,
            color=color,
            marker=marker,
            linestyle='--',
            linewidth=1.5,
            markersize=4,
            alpha=0.8,
            label=f'Top {i+1}: {lbl} {emoji}'
        )

    ax.set_xticks(x)
    ax.set_xticklabels(feat_labels, rotation=90, fontsize=7, color='#64748b')
    ax.tick_params(axis='y', colors='#64748b', labelsize=8)
    ax.set_title("Feature Vector Comparison: Query vs Top Results", color='#e2e8f0', fontsize=12, pad=10)

    ax.legend(
        loc='upper right',
        fontsize=8,
        facecolor='#1e293b',
        edgecolor='#334155',
        labelcolor='#e2e8f0',
        framealpha=0.9
    )

    ax.grid(True, alpha=0.12, color='#334155')

    for spine in ax.spines.values():
        spine.set_edgecolor('#1e293b')

    plt.tight_layout(pad=0.5)

    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight', facecolor='#0a0f1e')
    plt.close(fig)
    buf.seek(0)

    return base64.b64encode(buf.read()).decode('utf-8')


def get_feature_similarity_chart_b64(top_results):
    labels = [
        f"{r['rank']}. {r['file_name']}"
        for r in top_results
    ]
    metrics = [
        ("Overall", "similarity", "#10b981"),
        ("MFCC", "mfcc_similarity", "#6366f1"),
        ("Spectral", "spectral_similarity", "#f59e0b"),
        ("ZCR", "zcr_similarity", "#06b6d4"),
    ]

    fig_h = max(3.6, 0.48 * len(top_results) + 1.4)
    fig, ax = plt.subplots(figsize=(12, fig_h), facecolor='#0a0f1e')
    ax.set_facecolor('#0a0f1e')

    y = np.arange(len(labels))
    bar_h = 0.18
    offsets = np.linspace(-1.5 * bar_h, 1.5 * bar_h, len(metrics))

    for offset, (name, key, color) in zip(offsets, metrics):
        values = [float(r.get(key, 0.0)) for r in top_results]
        bars = ax.barh(y + offset, values, height=bar_h, color=color, alpha=0.88, label=name)
        for bar, value in zip(bars, values):
            ax.text(
                min(value + 1.0, 99.0),
                bar.get_y() + bar.get_height() / 2,
                f"{value:.1f}%",
                va='center',
                ha='left',
                fontsize=8,
                color='#cbd5e1'
            )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8, color='#cbd5e1')
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set_xlabel("Similarity to query (%)", color='#94a3b8', fontsize=9)
    ax.set_title("Feature Group Similarity by Result", color='#e2e8f0', fontsize=12, pad=10)
    ax.tick_params(axis='x', colors='#64748b', labelsize=8)
    ax.grid(True, axis='x', alpha=0.12, color='#334155')

    for spine in ax.spines.values():
        spine.set_edgecolor('#1e293b')

    ax.legend(
        loc='lower right',
        fontsize=8,
        facecolor='#1e293b',
        edgecolor='#334155',
        labelcolor='#e2e8f0',
        framealpha=0.9
    )

    plt.tight_layout(pad=0.7)
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight', facecolor='#0a0f1e')
    plt.close(fig)
    buf.seek(0)

    return base64.b64encode(buf.read()).decode('utf-8')


def get_feature_detail_chart_b64(query_scaled, top_results_scaled, top_labels, feature_slice, feature_labels, title):
    fig, ax = plt.subplots(figsize=(14, 4.2), facecolor='#0a0f1e')
    ax.set_facecolor('#0a0f1e')

    x = np.arange(len(feature_labels))
    query_values = query_scaled[feature_slice]

    ax.plot(
        x,
        query_values,
        color='#e2e8f0',
        marker='o',
        linestyle='-',
        linewidth=2.6,
        markersize=5,
        label='Query',
        zorder=6
    )

    palette = ['#6366f1', '#10b981', '#f59e0b', '#06b6d4', '#f43f5e']
    markers = ['s', '^', 'D', 'v', 'P']

    for i, (vec, lbl) in enumerate(zip(top_results_scaled[:5], top_labels[:5])):
        color = palette[i % len(palette)]
        marker = markers[i % len(markers)]
        ax.plot(
            x,
            vec[feature_slice],
            color=color,
            marker=marker,
            linestyle='--',
            linewidth=1.6,
            markersize=4,
            alpha=0.86,
            label=f'Top {i + 1}: {lbl}'
        )

    ax.set_xticks(x)
    ax.set_xticklabels(feature_labels, rotation=45, ha='right', fontsize=8, color='#64748b')
    ax.tick_params(axis='y', colors='#64748b', labelsize=8)
    ax.set_title(title, color='#e2e8f0', fontsize=12, pad=10)
    ax.set_ylabel("Standardized value", color='#94a3b8', fontsize=9)
    ax.grid(True, alpha=0.12, color='#334155')

    for spine in ax.spines.values():
        spine.set_edgecolor('#1e293b')

    ax.legend(
        loc='upper right',
        fontsize=8,
        facecolor='#1e293b',
        edgecolor='#334155',
        labelcolor='#e2e8f0',
        framealpha=0.9
    )

    plt.tight_layout(pad=0.7)
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight', facecolor='#0a0f1e')
    plt.close(fig)
    buf.seek(0)

    return base64.b64encode(buf.read()).decode('utf-8')


def build_mfcc_similarity_table(top_results, query_scaled, top_results_scaled):
    headers = (
        ["Result", "MFCC avg"] +
        [f"mean {i + 1}" for i in range(13)] +
        [f"std {i + 1}" for i in range(13)]
    )
    rows = []

    for result, vec in zip(top_results, top_results_scaled):
        mfcc_abs_diff = np.abs(query_scaled[0:26] - vec[0:26])
        mfcc_feature_sims = [
            round(float(1.0 / (1.0 + diff)) * 100, 1)
            for diff in mfcc_abs_diff
        ]

        rows.append({
            "rank": result["rank"],
            "label": result["label"],
            "file_name": result["file_name"],
            "mfcc_avg": result["mfcc_similarity"],
            "values": mfcc_feature_sims,
        })

    return {
        "headers": headers,
        "rows": rows,
    }


def _figure_to_b64(fig):
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight', facecolor='#0a0f1e')
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')


def _style_axis(ax, title=None, xlabel=None, ylabel=None):
    ax.set_facecolor('#0a0f1e')
    if title:
        ax.set_title(title, color='#e2e8f0', fontsize=11, pad=8)
    if xlabel:
        ax.set_xlabel(xlabel, color='#94a3b8', fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color='#94a3b8', fontsize=9)
    ax.tick_params(colors='#64748b', labelsize=8)
    ax.grid(True, alpha=0.12, color='#334155')
    for spine in ax.spines.values():
        spine.set_edgecolor('#1e293b')


def _pre_emphasis(y, coefficient=0.97):
    if len(y) < 2:
        return y.copy()
    return np.append(y[0], y[1:] - coefficient * y[:-1])


def _frame_signal(y, frame_length, hop_length):
    if len(y) < frame_length:
        y = librosa.util.pad_center(y, size=frame_length)

    frame_count = 1 + int(np.ceil((len(y) - frame_length) / hop_length))
    padded_length = (frame_count - 1) * hop_length + frame_length
    padded = np.pad(y, (0, max(0, padded_length - len(y))))

    frames = librosa.util.frame(
        padded,
        frame_length=frame_length,
        hop_length=hop_length
    ).T
    return frames, padded


def _log_mel(segment, sr, n_mels=40, n_fft=1024, hop_length=256):
    mel = librosa.feature.melspectrogram(
        y=segment,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        power=2.0
    )
    return librosa.power_to_db(mel, ref=np.max)


def _mfcc_matrix(segment, sr, n_mfcc=13, n_fft=1024, hop_length=256):
    return librosa.feature.mfcc(
        y=segment,
        sr=sr,
        n_mfcc=n_mfcc,
        n_fft=n_fft,
        hop_length=hop_length
    )


def _load_db_window(file_path, window_index, window_samples, hop_samples):
    try:
        if not file_path or not os.path.exists(file_path):
            return np.zeros(window_samples)

        y, _ = librosa.load(file_path, sr=SR)
        required_len = int(window_index) * hop_samples + window_samples

        if len(y) < required_len:
            y = np.pad(y, (0, required_len - len(y)))

        start = int(window_index) * hop_samples
        return y[start:start + window_samples]
    except Exception:
        return np.zeros(window_samples)


def build_mfcc_extraction_steps(y, sr):
    frame_length = int(0.025 * sr)
    hop_length = int(0.010 * sr)
    emphasized = _pre_emphasis(y)
    frames, padded = _frame_signal(emphasized, frame_length, hop_length)
    frame_energy = np.sum(frames ** 2, axis=1)
    focus_idx = int(np.argmax(frame_energy)) if len(frame_energy) else 0
    focus_frame = frames[focus_idx]
    hamming = np.hamming(frame_length)
    windowed_frame = focus_frame * hamming

    steps = []

    steps.append({
        "title": "Step 1: Load and Visualize Audio Signal",
        "description": f"Loaded query audio at {sr} Hz. Duration: {len(y) / sr:.2f}s.",
        "chart": get_waveform_b64(y, sr, "Step 1: Query Waveform")
    })

    fig, ax = plt.subplots(figsize=(10, 2.8), facecolor='#0a0f1e')
    show_samples = min(len(y), int(0.18 * sr))
    t = np.arange(show_samples) / sr
    ax.plot(t, y[:show_samples], color='#818cf8', linewidth=1.1, label='Original')
    ax.plot(t, emphasized[:show_samples], color='#10b981', linewidth=1.0, alpha=0.85, label='Pre-emphasized')
    _style_axis(ax, "Step 2: Pre-emphasis", "Time (s)", "Amplitude")
    ax.legend(loc='upper right', fontsize=8, facecolor='#1e293b',
              edgecolor='#334155', labelcolor='#e2e8f0')
    plt.tight_layout(pad=0.5)
    steps.append({
        "title": "Step 2: Pre-emphasis",
        "description": "Apply y[t] = x[t] - 0.97*x[t-1] to emphasize higher frequencies.",
        "chart": _figure_to_b64(fig)
    })

    fig, ax = plt.subplots(figsize=(10, 2.8), facecolor='#0a0f1e')
    display_frames = min(8, frames.shape[0])
    display_samples = min(len(padded), frame_length + max(0, display_frames - 1) * hop_length)
    t = np.arange(display_samples) / sr
    ax.plot(t, padded[:display_samples], color='#818cf8', linewidth=1.0)
    for i in range(display_frames):
        start = i * hop_length / sr
        end = (i * hop_length + frame_length) / sr
        ax.axvspan(start, end, color='#6366f1', alpha=0.08 if i % 2 == 0 else 0.14)
        ax.axvline(start, color='#334155', alpha=0.45, linewidth=0.8)
    _style_axis(ax, "Step 3: Framing", "Time (s)", "Amplitude")
    plt.tight_layout(pad=0.5)
    steps.append({
        "title": "Step 3: Framing",
        "description": f"Frame length: 25ms ({frame_length} samples), hop: 10ms ({hop_length} samples), total frames: {frames.shape[0]}.",
        "chart": _figure_to_b64(fig)
    })

    fig, ax = plt.subplots(figsize=(10, 2.8), facecolor='#0a0f1e')
    t = np.arange(frame_length) / sr
    ax.plot(t, focus_frame, color='#818cf8', linewidth=1.0, label='Frame')
    ax.plot(t, windowed_frame, color='#10b981', linewidth=1.0, label='After Hamming window')
    _style_axis(ax, "Step 4: Windowing", "Time within frame (s)", "Amplitude")
    ax.legend(loc='upper right', fontsize=8, facecolor='#1e293b',
              edgecolor='#334155', labelcolor='#e2e8f0')
    plt.tight_layout(pad=0.5)
    steps.append({
        "title": "Step 4: Windowing",
        "description": f"Apply a Hamming window to frame #{focus_idx} to reduce edge discontinuities.",
        "chart": _figure_to_b64(fig)
    })

    n_fft = 2048
    power = np.abs(np.fft.rfft(windowed_frame, n=n_fft)) ** 2
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    power_db = librosa.power_to_db(power, ref=np.max)
    fig, ax = plt.subplots(figsize=(10, 2.8), facecolor='#0a0f1e')
    ax.plot(freqs, power_db, color='#06b6d4', linewidth=1.0)
    ax.set_xlim(0, sr / 2)
    _style_axis(ax, "Step 5: Fast Fourier Transform", "Frequency (Hz)", "Power (dB)")
    plt.tight_layout(pad=0.5)
    steps.append({
        "title": "Step 5: Fast Fourier Transform",
        "description": "Convert the windowed frame from time domain to frequency domain.",
        "chart": _figure_to_b64(fig)
    })

    mel_db = _log_mel(y, sr)
    fig, ax = plt.subplots(figsize=(10, 3.2), facecolor='#0a0f1e')
    ax.set_facecolor('#0a0f1e')
    img = librosa.display.specshow(
        mel_db,
        sr=sr,
        hop_length=256,
        x_axis='time',
        y_axis='mel',
        cmap='magma',
        ax=ax
    )
    fig.colorbar(img, ax=ax, format='%+2.0f dB')
    _style_axis(ax, "Step 6: Mel-filterbank Energies", "Time (s)", "Mel frequency")
    plt.tight_layout(pad=0.5)
    steps.append({
        "title": "Step 6: Apply Mel-filterbank",
        "description": "Map FFT power spectra onto Mel-frequency bins and convert energies to dB.",
        "chart": _figure_to_b64(fig)
    })

    mfcc = librosa.feature.mfcc(S=mel_db, n_mfcc=13)
    fig, ax = plt.subplots(figsize=(10, 3.2), facecolor='#0a0f1e')
    ax.set_facecolor('#0a0f1e')
    img = librosa.display.specshow(
        mfcc,
        sr=sr,
        hop_length=256,
        x_axis='time',
        cmap='coolwarm',
        ax=ax
    )
    ax.set_ylabel("MFCC coefficient", color='#94a3b8', fontsize=9)
    ax.set_yticks(np.arange(0, 13, 2))
    ax.set_yticklabels([str(i + 1) for i in range(0, 13, 2)], color='#64748b')
    fig.colorbar(img, ax=ax)
    _style_axis(ax, "Step 7: Discrete Cosine Transform to MFCC", "Time (s)", None)
    plt.tight_layout(pad=0.5)
    steps.append({
        "title": "Step 7: DCT to MFCC",
        "description": "Apply DCT to log-Mel energies to obtain MFCC coefficients.",
        "chart": _figure_to_b64(fig)
    })

    return steps


def build_selected_window_table(top_results, best_row_by_file, query_window_records, df):
    rows = []
    for result in top_results:
        match = best_row_by_file.get(result["file_path"])
        if not match:
            continue

        query_idx = int(match["query_window"])
        db_idx = int(match["idx"])
        query_record = query_window_records[query_idx]
        db_window = int(df.loc[db_idx, 'window_index'])
        best_mfcc_similarity = distance_to_similarity_pct(match.get("mfcc_dist", 0.0))

        rows.append({
            "rank": result["rank"],
            "file_name": result["file_name"],
            "label": result["label"],
            "query_window": query_idx,
            "query_time": f"{query_record['start_sample'] / SR:.2f}s-{query_record['end_sample'] / SR:.2f}s",
            "db_window": db_window,
            "mfcc_similarity": best_mfcc_similarity,
            "avg_mfcc_similarity": result["mfcc_similarity"],
        })

    return {
        "headers": ["Rank", "File", "Label", "Query window", "Query time", "DB window", "Best MFCC", "Avg MFCC"],
        "rows": rows,
    }


def get_selected_logmel_comparison_b64(top_results, best_row_by_file, query_window_records, df, window_samples, hop_samples):
    if not top_results:
        return None

    row_count = len(top_results)
    fig, axes = plt.subplots(row_count, 2, figsize=(11, max(2.6, 2.2 * row_count)), facecolor='#0a0f1e')
    if row_count == 1:
        axes = np.array([axes])

    for i, result in enumerate(top_results):
        match = best_row_by_file.get(result["file_path"])
        query_segment = query_window_records[int(match["query_window"])]["segment"]
        db_window = int(df.loc[int(match["idx"]), 'window_index'])
        db_segment = _load_db_window(result["file_path"], db_window, window_samples, hop_samples)

        for col, (segment, title) in enumerate([
            (query_segment, f"Query window {match['query_window']}"),
            (db_segment, f"Top {result['rank']}: {result['file_name']} window {db_window}")
        ]):
            ax = axes[i, col]
            ax.set_facecolor('#0a0f1e')
            mel_db = _log_mel(segment, SR)
            librosa.display.specshow(
                mel_db,
                sr=SR,
                hop_length=256,
                x_axis='time',
                y_axis='mel',
                cmap='magma',
                ax=ax
            )
            _style_axis(ax, title, "Time (s)", "Mel")

    fig.suptitle("Selected Window Log-Mel Comparison", color='#e2e8f0', fontsize=13)
    plt.tight_layout(pad=0.6)
    return _figure_to_b64(fig)


def get_selected_mfcc_heatmap_b64(top_results, best_row_by_file, query_window_records, df, window_samples, hop_samples):
    if not top_results:
        return None

    row_count = len(top_results)
    fig, axes = plt.subplots(row_count, 2, figsize=(11, max(2.6, 2.2 * row_count)), facecolor='#0a0f1e')
    if row_count == 1:
        axes = np.array([axes])

    for i, result in enumerate(top_results):
        match = best_row_by_file.get(result["file_path"])
        query_segment = query_window_records[int(match["query_window"])]["segment"]
        db_window = int(df.loc[int(match["idx"]), 'window_index'])
        db_segment = _load_db_window(result["file_path"], db_window, window_samples, hop_samples)

        for col, (segment, title) in enumerate([
            (query_segment, f"Query window {match['query_window']}"),
            (db_segment, f"Top {result['rank']}: {result['file_name']} window {db_window}")
        ]):
            ax = axes[i, col]
            ax.set_facecolor('#0a0f1e')
            mfcc = _mfcc_matrix(segment, SR)
            librosa.display.specshow(
                mfcc,
                sr=SR,
                hop_length=256,
                x_axis='time',
                cmap='coolwarm',
                ax=ax
            )
            _style_axis(ax, title, "Time (s)", "MFCC")

    fig.suptitle("Selected Window MFCC Heatmap Comparison", color='#e2e8f0', fontsize=13)
    plt.tight_layout(pad=0.6)
    return _figure_to_b64(fig)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/stats')
def api_stats():
    return jsonify(get_db_stats())


@app.route('/api/index/start', methods=['POST'])
def api_index_start():
    if indexer.indexing_status.get("running"):
        return jsonify({"error": "Indexing already in progress"}), 400

    data = request.get_json(silent=True) or {}
    base_dir = data.get("base_dir", ANIMAL_SOUND_DIR)

    if not os.path.exists(base_dir):
        return jsonify({"error": f"Directory not found: {base_dir}"}), 400

    thread = threading.Thread(target=indexer.run_indexing, args=(base_dir,))
    thread.daemon = True
    thread.start()

    return jsonify({"message": "Indexing started", "base_dir": base_dir})


@app.route('/api/index/status')
def api_index_status():
    return jsonify(indexer.indexing_status)


@app.route('/api/search', methods=['POST'])
def api_search():
    if 'audio' not in request.files:
        return jsonify({"error": "No audio file provided"}), 400

    file = request.files['audio']

    if file.filename == '':
        return jsonify({"error": "No file selected"}), 400

    top_k = int(request.form.get('top_k', 5))
    tmp_path = None

    try:
        suffix = os.path.splitext(secure_filename(file.filename))[1] or '.wav'

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            file.save(tmp.name)
            tmp_path = tmp.name

        # 1. Tiền xử lý audio đầu vào
        y_raw, sr_raw = librosa.load(tmp_path, sr=SR)
        y_clean = clean_audio_signal(y_raw, SR, max_duration=15.0)

        # 2. Tải toàn bộ database
        db = get_db_connection()
        cursor = db.cursor(dictionary=True)
        cursor.execute("SELECT * FROM audio_features")
        rows = cursor.fetchall()
        cursor.close()
        db.close()

        df = pd.DataFrame(rows)

        if df.empty:
            return jsonify({"error": "Database is empty. Please index audio files first."}), 400

        feature_cols = [
            c for c in df.columns
            if c not in ['id', 'file_path', 'window_index', 'label']
        ]

        db_matrix = df[feature_cols].values.astype(float)

        # 3. Chuẩn hóa toàn bộ đặc trưng
        scaler = StandardScaler()
        db_scaled = scaler.fit_transform(db_matrix)

        # Tách database thành 3 nhóm đặc trưng
        db_mfcc = db_scaled[:, 0:26]
        db_spectral = db_scaled[:, 26:32]
        db_zcr = db_scaled[:, 32:34]

        # 4. Trích xuất đặc trưng theo từng cửa sổ của query
        WINDOW_SEC = 1.0
        HOP_SEC = 0.5

        window_samples = int(WINDOW_SEC * SR)
        hop_samples = int(HOP_SEC * SR)

        if len(y_clean) < window_samples:
            y_clean = librosa.util.pad_center(y_clean, size=window_samples)

        start_sample = 0
        query_windows_scaled = []
        query_window_records = []
        first_query_vector = None

        while start_sample + window_samples <= len(y_clean):
            y_segment = y_clean[start_sample:start_sample + window_samples]
            q_vec = get_features(y_segment, SR)

            if q_vec is not None and len(q_vec) == 34:
                if first_query_vector is None:
                    first_query_vector = q_vec

                q_scaled = scaler.transform(q_vec.reshape(1, -1))[0]
                query_windows_scaled.append(q_scaled)
                query_window_records.append({
                    "window_index": len(query_window_records),
                    "start_sample": start_sample,
                    "end_sample": start_sample + window_samples,
                    "segment": y_segment.copy(),
                    "vector": q_vec,
                    "scaled": q_scaled,
                })

            start_sample += hop_samples

        if not query_windows_scaled:
            return jsonify({"error": "Audio quá ngắn, không đủ trích xuất 1 cửa sổ."}), 400

        # 5. Mixed metric toàn DB
        # MFCC: cosine
        # Spectral: Euclidean
        # ZCR: Euclidean
        file_scores = defaultdict(list)
        feature_scores = defaultdict(lambda: {
            "mfcc": [],
            "spectral": [],
            "zcr": [],
        })
        best_row_by_file = {}

        for q_record in query_window_records:
            q_scaled = q_record["scaled"]
            q_mfcc = q_scaled[0:26]
            q_spectral = q_scaled[26:32]
            q_zcr = q_scaled[32:34]

            mfcc_dist = cdist(db_mfcc, [q_mfcc], metric='cosine').flatten()
            spectral_dist = cdist(db_spectral, [q_spectral], metric='euclidean').flatten()
            zcr_dist = cdist(db_zcr, [q_zcr], metric='euclidean').flatten()

            mfcc_dist = np.nan_to_num(mfcc_dist, nan=1.0, posinf=1.0, neginf=1.0)

            # Chia theo căn số chiều để Euclidean của nhóm nhiều chiều không lấn át quá mạnh.
            spectral_dist = spectral_dist / np.sqrt(6)
            zcr_dist = zcr_dist / np.sqrt(2)

            final_dists = (
                0.7 * mfcc_dist +
                0.2 * spectral_dist +
                0.1 * zcr_dist
            )

            df['_temp_dist'] = final_dists
            df['_mfcc_dist'] = mfcc_dist
            df['_spectral_dist'] = spectral_dist
            df['_zcr_dist'] = zcr_dist

            best_indices = df.groupby('file_path')['_temp_dist'].idxmin()
            best_matches = df.loc[
                best_indices,
                ['file_path', 'window_index', '_temp_dist', '_mfcc_dist', '_spectral_dist', '_zcr_dist']
            ]

            for row_idx, match in best_matches.iterrows():
                filepath = match['file_path']
                dist = float(match['_temp_dist'])
                file_scores[filepath].append(dist)
                feature_scores[filepath]["mfcc"].append(float(match['_mfcc_dist']))
                feature_scores[filepath]["spectral"].append(float(match['_spectral_dist']))
                feature_scores[filepath]["zcr"].append(float(match['_zcr_dist']))

                if filepath not in best_row_by_file or dist < best_row_by_file[filepath]["dist"]:
                    best_row_by_file[filepath] = {
                        "dist": dist,
                        "idx": int(row_idx),
                        "query_window": int(q_record["window_index"]),
                        "db_window": int(match["window_index"]),
                        "mfcc_dist": float(match["_mfcc_dist"]),
                    }

        # 6. Tổng hợp kết quả cuối cùng
        results = []
        top_scaled_vecs = []
        top_labels = []

        for filepath, dist_list in file_scores.items():
            avg_dist = float(np.mean(dist_list))
            mfcc_avg = float(np.mean(feature_scores[filepath]["mfcc"]))
            spectral_avg = float(np.mean(feature_scores[filepath]["spectral"]))
            zcr_avg = float(np.mean(feature_scores[filepath]["zcr"]))

            # Với mixed metric, distance có thể lớn hơn 1.
            # Công thức này ổn định hơn so với 1 - distance.
            similarity = distance_to_similarity_pct(avg_dist)

            label = df[df['file_path'] == filepath]['label'].iloc[0]

            results.append({
                "label": label,
                "emoji": ANIMAL_EMOJI.get(label, "🔊"),
                "file_path": filepath,
                "file_name": os.path.basename(filepath),
                "hybrid_score": round(avg_dist, 4),
                "mfcc_score": round(mfcc_avg, 4),
                "spectral_score": round(spectral_avg, 4),
                "zcr_score": round(zcr_avg, 4),
                "similarity": similarity,
                "mfcc_similarity": distance_to_similarity_pct(mfcc_avg),
                "spectral_similarity": distance_to_similarity_pct(spectral_avg),
                "zcr_similarity": distance_to_similarity_pct(zcr_avg),
            })

        results.sort(key=lambda x: x['hybrid_score'])
        top_results = results[:top_k]

        for idx, res in enumerate(top_results):
            res["rank"] = idx + 1

            idx_in_db = best_row_by_file.get(res['file_path'], {}).get("idx")

            if idx_in_db is None:
                top_window = df[df['file_path'] == res['file_path']].iloc[0]
                idx_in_db = top_window.name

            top_scaled_vecs.append(db_scaled[idx_in_db])
            top_labels.append(res['label'])

        # 7. Generate feature debug charts
        query_plot_vector = scaler.transform(first_query_vector.reshape(1, -1))[0]
        mfcc_similarity_table = build_mfcc_similarity_table(
            top_results,
            query_plot_vector,
            top_scaled_vecs
        )
        selected_window_table = build_selected_window_table(
            top_results,
            best_row_by_file,
            query_window_records,
            df
        )
        feature_similarity_b64 = get_feature_similarity_chart_b64(top_results)
        comparison_b64 = get_comparison_chart_b64(
            query_plot_vector,
            top_scaled_vecs,
            top_labels
        )
        mfcc_detail_b64 = get_feature_detail_chart_b64(
            query_plot_vector,
            top_scaled_vecs,
            top_labels,
            slice(0, 26),
            [f'MFCC mean {i + 1}' for i in range(13)] + [f'MFCC std {i + 1}' for i in range(13)],
            "MFCC Feature Comparison"
        )
        mfcc_extraction_steps = build_mfcc_extraction_steps(y_clean, SR)
        selected_logmel_b64 = get_selected_logmel_comparison_b64(
            top_results,
            best_row_by_file,
            query_window_records,
            df,
            window_samples,
            hop_samples
        )
        selected_mfcc_heatmap_b64 = get_selected_mfcc_heatmap_b64(
            top_results,
            best_row_by_file,
            query_window_records,
            df,
            window_samples,
            hop_samples
        )

        return jsonify({
            "results": top_results,
            "query_features": {
                "mfcc_mean": [round(float(v), 3) for v in first_query_vector[:13]],
                "centroid_mean": round(float(first_query_vector[26]), 2),
                "zcr_mean": round(float(first_query_vector[32]), 5),
            },
            "charts": {
                "feature_similarity": feature_similarity_b64,
                "comparison": comparison_b64,
                "mfcc_detail": mfcc_detail_b64,
            },
            "debug_tables": {
                "mfcc": mfcc_similarity_table,
            },
            "mfcc_debug": {
                "query_steps": mfcc_extraction_steps,
                "selected_windows": selected_window_table,
                "selected_logmel": selected_logmel_b64,
                "selected_mfcc_heatmap": selected_mfcc_heatmap_b64,
            },
            "db_total": len(df),
        })

    except Exception as e:
        import traceback
        return jsonify({
            "error": str(e),
            "traceback": traceback.format_exc()
        }), 500

    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.route('/api/play')
def play_audio():
    file_path = request.args.get('path')

    if not file_path or not os.path.exists(file_path):
        return "Not found", 404

    directory = os.path.dirname(file_path)
    filename = os.path.basename(file_path)

    return send_from_directory(directory, filename)


@app.route('/api/db/clear', methods=['POST'])
def api_db_clear():
    try:
        db = get_db_connection()
        cursor = db.cursor()
        cursor.execute("TRUNCATE TABLE audio_features")
        db.commit()
        cursor.close()
        db.close()

        return jsonify({"message": "Database cleared successfully"})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    import sys

    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

    print("Animal Sound Retrieval System")
    print("=" * 40)

    ensure_database_exists()

    print(f"Animal Sound Directory: {ANIMAL_SOUND_DIR}")
    print("Starting server at http://localhost:5001")

    app.run(debug=True, host='0.0.0.0', port=5001)

# import os
# import io
# import json
# import base64
# import warnings
# import tempfile
# import threading

# import librosa
# import numpy as np
# import pandas as pd
# import soundfile as sf
# import matplotlib
# matplotlib.use('Agg')  # Non-interactive backend for server use
# import matplotlib.pyplot as plt
# import mysql.connector

# from flask import Flask, request, jsonify, render_template, send_from_directory
# from scipy.signal import butter, lfilter
# from scipy.spatial import distance
# from scipy.spatial.distance import cdist # Import hàm cdist để tính toán khoảng cách hàng loạt
# from sklearn.preprocessing import StandardScaler, MinMaxScaler
# from werkzeug.utils import secure_filename

# from pre_processing import clean_audio_signal
# from extract_audio_features import get_features

# from config import BASE_DIR, ANIMAL_SOUND_DIR, SR, DB_CONFIG, ANIMAL_EMOJI
# from database import get_db_connection, ensure_database_exists, get_db_stats
# import indexer

# app = Flask(__name__)
# app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max upload


# def get_waveform_b64(y, sr, title="Waveform"):
#     """Generate waveform plot and return as base64 string."""
#     fig, ax = plt.subplots(figsize=(8, 2.5), facecolor='#0a0f1e')
#     ax.set_facecolor('#0a0f1e')
#     times = np.linspace(0, len(y) / sr, len(y))
#     ax.plot(times, y, color='#6366f1', linewidth=0.8, alpha=0.9)
#     ax.fill_between(times, y, alpha=0.3, color='#818cf8')
#     ax.set_title(title, color='#e2e8f0', fontsize=11, pad=8)
#     ax.set_xlabel("Time (s)", color='#94a3b8', fontsize=9)
#     ax.set_ylabel("Amplitude", color='#94a3b8', fontsize=9)
#     ax.tick_params(colors='#64748b', labelsize=8)
#     for spine in ax.spines.values():
#         spine.set_edgecolor('#1e293b')
#     ax.grid(True, alpha=0.15, color='#334155')
#     plt.tight_layout(pad=0.5)
#     buf = io.BytesIO()
#     plt.savefig(buf, format='png', dpi=100, bbox_inches='tight', facecolor='#0a0f1e')
#     plt.close(fig)
#     buf.seek(0)
#     return base64.b64encode(buf.read()).decode('utf-8')

# def get_spectrogram_b64(y, sr):
#     """Generate mel spectrogram and return as base64."""
#     fig, ax = plt.subplots(figsize=(8, 3), facecolor='#0a0f1e')
#     ax.set_facecolor('#0a0f1e')
#     S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64)
#     S_db = librosa.power_to_db(S, ref=np.max)
#     img = librosa.display.specshow(S_db, sr=sr, x_axis='time', y_axis='mel',
#                                     ax=ax, cmap='magma')
#     fig.colorbar(img, ax=ax, format='%+2.0f dB', label='dB')
#     ax.set_title("Mel Spectrogram", color='#e2e8f0', fontsize=11, pad=8)
#     ax.set_xlabel("Time (s)", color='#94a3b8', fontsize=9)
#     ax.set_ylabel("Frequency (Hz)", color='#94a3b8', fontsize=9)
#     ax.tick_params(colors='#64748b', labelsize=8)
#     for spine in ax.spines.values():
#         spine.set_edgecolor('#1e293b')
#     plt.tight_layout(pad=0.5)
#     buf = io.BytesIO()
#     plt.savefig(buf, format='png', dpi=100, bbox_inches='tight', facecolor='#0a0f1e')
#     plt.close(fig)
#     buf.seek(0)
#     return base64.b64encode(buf.read()).decode('utf-8')

# def get_comparison_chart_b64(query_scaled, top_results_scaled, top_labels):
#     """Generate feature comparison chart."""
#     feat_labels = [f'M{i+1}' for i in range(13)] + [f'S{i+1}' for i in range(13)] + \
#                   ['Cen_m', 'Cen_s', 'Rol_m', 'Rol_s', 'Bnd_m', 'Bnd_s', 'ZCR_m', 'ZCR_s']
    
#     fig, ax = plt.subplots(figsize=(14, 4.5), facecolor='#0a0f1e')
#     ax.set_facecolor('#0a0f1e')
    
#     x = np.arange(len(feat_labels))
#     ax.plot(x, query_scaled, color='#6366f1', marker='o', linestyle='-',
#             linewidth=2.5, markersize=5, label='Query', zorder=5)
    
#     palette = ['#f43f5e', '#10b981', '#f59e0b', '#06b6d4', '#8b5cf6']
#     markers = ['s', '^', 'D', 'v', 'P']
    
#     for i, (vec, lbl) in enumerate(zip(top_results_scaled, top_labels)):
#         emoji = ANIMAL_EMOJI.get(lbl, "")
#         color = palette[i % len(palette)]
#         marker = markers[i % len(markers)]
#         ax.plot(x, vec, color=color, marker=marker,
#                 linestyle='--', linewidth=1.5, markersize=4, alpha=0.8,
#                 label=f'Top {i+1}: {lbl} {emoji}')
    
#     ax.set_xticks(x)
#     ax.set_xticklabels(feat_labels, rotation=90, fontsize=7, color='#64748b')
#     ax.tick_params(axis='y', colors='#64748b', labelsize=8)
#     ax.set_title("Feature Vector Comparison: Query vs Top Results", color='#e2e8f0', fontsize=12, pad=10)
#     ax.legend(loc='upper right', fontsize=8, facecolor='#1e293b',
#               edgecolor='#334155', labelcolor='#e2e8f0', framealpha=0.9)
#     ax.grid(True, alpha=0.12, color='#334155')
#     for spine in ax.spines.values():
#         spine.set_edgecolor('#1e293b')
#     plt.tight_layout(pad=0.5)
#     buf = io.BytesIO()
#     plt.savefig(buf, format='png', dpi=100, bbox_inches='tight', facecolor='#0a0f1e')
#     plt.close(fig)
#     buf.seek(0)
#     return base64.b64encode(buf.read()).decode('utf-8')

# # FLASK ROUTES

# @app.route('/')
# def index():
#     return render_template('index.html')

# @app.route('/api/stats')
# def api_stats():
#     return jsonify(get_db_stats())

# @app.route('/api/index/start', methods=['POST'])
# def api_index_start():
#     if indexer.indexing_status.get("running"):
#         return jsonify({"error": "Indexing already in progress"}), 400
    
#     data = request.get_json(silent=True) or {}
#     base_dir = data.get("base_dir", ANIMAL_SOUND_DIR)
    
#     if not os.path.exists(base_dir):
#         return jsonify({"error": f"Directory not found: {base_dir}"}), 400
    
#     thread = threading.Thread(target=indexer.run_indexing, args=(base_dir,))
#     thread.daemon = True
#     thread.start()
#     return jsonify({"message": "Indexing started", "base_dir": base_dir})

# @app.route('/api/index/status')
# def api_index_status():
#     return jsonify(indexer.indexing_status)

# @app.route('/api/search', methods=['POST'])
# def api_search():
#     if 'audio' not in request.files:
#         return jsonify({"error": "No audio file provided"}), 400
    
#     file = request.files['audio']
#     if file.filename == '':
#         return jsonify({"error": "No file selected"}), 400
    
#     top_k = int(request.form.get('top_k', 5))
    
#     tmp_path = None
#     try:
#         suffix = os.path.splitext(secure_filename(file.filename))[1] or '.wav'
#         with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
#             file.save(tmp.name)
#             tmp_path = tmp.name
        
#         # 1. TIỀN XỬ LÝ AUDIO ĐẦU VÀO (Bỏ giới hạn 5s, max 15s)
#         y_raw, sr_raw = librosa.load(tmp_path, sr=SR)
#         y_clean = clean_audio_signal(y_raw, SR, max_duration=15.0)
        
#         # 2. TẢI TOÀN BỘ CƠ SỞ DỮ LIỆU LÊN PANDAS
#         db = get_db_connection()
#         cursor = db.cursor(dictionary=True)
#         cursor.execute("SELECT * FROM audio_features")
#         rows = cursor.fetchall()
#         df = pd.DataFrame(rows)
#         cursor.close()
#         db.close()
        
#         if df.empty:
#             return jsonify({"error": "Database is empty. Please index audio files first."}), 400
        
#         # Tự động lấy các cột đặc trưng 
#         feature_cols = [c for c in df.columns if c not in ['id', 'file_path', 'window_index', 'label']]
#         db_matrix = df[feature_cols].values
        
#         # Chuẩn hóa Z-score toàn cục dựa trên dữ liệu DB
#         scaler = StandardScaler()
#         db_scaled = scaler.fit_transform(db_matrix)
        
#         # 3. TRÍCH XUẤT CỬA SỔ CHO FILE QUERY
#         WINDOW_SEC = 1.0
#         HOP_SEC = 0.5
#         window_samples = int(WINDOW_SEC * SR)
#         hop_samples = int(HOP_SEC * SR)
        
#         if len(y_clean) < window_samples:
#             # Tự động chèn khoảng lặng vào 2 đầu cho đủ 1 cửa sổ
#             y_clean = librosa.util.pad_center(y_clean, size=window_samples)
        
#         start_sample = 0
#         query_windows_scaled = []
#         first_query_vector = None 
        
#         while start_sample + window_samples <= len(y_clean):
#             y_segment = y_clean[start_sample : start_sample + window_samples]
#             q_vec = get_features(y_segment, SR)
            
#             if q_vec is not None and len(q_vec) == 34:
#                 if first_query_vector is None:
#                     first_query_vector = q_vec
                    
#                 # Chuẩn hóa Z-Score cho cửa sổ query (Không dùng đánh trọng số nữa)
#                 q_scaled = scaler.transform(q_vec.reshape(1, -1))[0]
#                 query_windows_scaled.append(q_scaled)
                
#             start_sample += hop_samples
            
#         if not query_windows_scaled:
#             return jsonify({"error": "Audio quá ngắn, không đủ trích xuất 1 cửa sổ."}), 400

#         # =======================================================
#         # PHỄU LỌC 3 TẦNG VÀ MIN POOLING (LAYERED FILTERING)
#         # =======================================================
#         from collections import defaultdict
        
#         file_scores = defaultdict(list)
#         df['db_idx'] = range(len(df)) # Lưu vết vị trí dòng để truy ngược ma trận sau khi lọc
        
#         # Duyệt qua từng cửa sổ nhỏ của file âm thanh người dùng
#         for q_scaled in query_windows_scaled:
            
#             # Cắt 34 chiều thành 3 Layer
#             # Layer 3: MFCC (26 chiều đầu)
#             # Layer 2: Spectral (6 chiều tiếp theo)
#             # Layer 1: ZCR (2 chiều cuối)
#             q_l3 = q_scaled[0:26] 
#             q_l2 = q_scaled[26:32]
#             q_l1 = q_scaled[32:34]
            
#             # --- TẦNG 1: LỌC VẬT LÝ (ZCR) ---
#             db_l1 = db_scaled[:, 32:34]
#             # Tính Euclidean đồng loạt và lấy Top 1000
#             df['dist1'] = np.linalg.norm(db_l1 - q_l1, axis=1)
#             l1_filtered = df.nsmallest(1000, 'dist1').copy()
            
#             # --- TẦNG 2: LỌC ÂM SẮC (Spectral) ---
#             l1_indices = l1_filtered['db_idx'].values
#             db_l2 = db_scaled[l1_indices, 26:32]
            
#             # Tính Euclidean đồng loạt trên tập ứng viên Top 1000 và lấy Top 200
#             l1_filtered['dist2'] = np.linalg.norm(db_l2 - q_l2, axis=1)
#             l2_filtered = l1_filtered.nsmallest(200, 'dist2').copy()
            
#             # --- TẦNG 3: SO KHỚP ĐỊNH DANH (MFCC) ---
#             l2_indices = l2_filtered['db_idx'].values
#             db_l3 = db_scaled[l2_indices, 0:26]
            
#             # Dùng cdist tính Cosine siêu tốc trên tập ứng viên Top 200
#             dist3 = cdist(db_l3, [q_l3], metric='cosine').flatten()
#             l2_filtered['dist3'] = dist3
            
#             # --- TỔNG HỢP: MIN POOLING ---
#             # Với cửa sổ query này, tìm ra đoạn giống nhất của mỗi file trong số các ứng viên còn lại
#             best_matches = l2_filtered.groupby('file_path')['dist3'].min()
            
#             for filepath, dist in best_matches.items():
#                 file_scores[filepath].append(dist)

#         # 4. TỔNG HỢP KẾT QUẢ CUỐI CÙNG
#         results = []
#         top_scaled_vecs = []
#         top_labels = []
        
#         for filepath, dist_list in file_scores.items():
#             # Điểm của file = Trung bình cộng điểm (Cosine distance) của các cửa sổ
#             avg_dist = np.mean(dist_list) 
#             similarity = max(0.0, 1.0 - avg_dist)
            
#             label = df[df['file_path'] == filepath]['label'].iloc[0]
            
#             results.append({
#                 "label": label,
#                 "emoji": ANIMAL_EMOJI.get(label, "🔊"),
#                 "file_path": filepath,
#                 "file_name": os.path.basename(filepath),
#                 "hybrid_score": round(float(avg_dist), 4),
#                 "similarity": round(float(similarity) * 100, 1)
#             })
            
#         # Sắp xếp kết quả (Khoảng cách nhỏ nhất -> Lên Top 1)
#         results.sort(key=lambda x: x['hybrid_score'])
#         top_results = results[:top_k]
        
#         # Lấy dữ liệu vector cho biểu đồ
#         for idx, res in enumerate(top_results):
#             res["rank"] = idx + 1
#             top_window = df[df['file_path'] == res['file_path']].iloc[0]
#             idx_in_db = top_window['db_idx']
#             top_scaled_vecs.append(db_scaled[idx_in_db])
#             top_labels.append(res['label'])

#         # 5. SINH BIỂU ĐỒ (Giữ nguyên như cũ)
#         waveform_raw_b64 = get_waveform_b64(y_raw, sr_raw, "Original Waveform")
#         waveform_clean_b64 = get_waveform_b64(y_clean, SR, "Processed Waveform")
#         spectrogram_b64 = get_spectrogram_b64(y_clean, SR)
        
#         query_plot_vector = scaler.transform(first_query_vector.reshape(1, -1))[0]
#         comparison_b64 = get_comparison_chart_b64(query_plot_vector, top_scaled_vecs, top_labels)
        
#         return jsonify({
#             "results": top_results,
#             "query_features": {
#                 "mfcc_mean": [round(float(v), 3) for v in first_query_vector[:13]],
#                 "centroid_mean": round(float(first_query_vector[26]), 2),
#                 "zcr_mean": round(float(first_query_vector[32]), 5),
#             },
#             "charts": {
#                 "waveform_raw": waveform_raw_b64,
#                 "waveform_clean": waveform_clean_b64,
#                 "spectrogram": spectrogram_b64,
#                 "comparison": comparison_b64,
#             },
#             "db_total": len(df),
#         })
    
#     except Exception as e:
#         import traceback
#         return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500
    
#     finally:
#         if tmp_path and os.path.exists(tmp_path):
#             os.remove(tmp_path)

# @app.route('/api/play')
# def play_audio():
#     file_path = request.args.get('path')
#     if not file_path or not os.path.exists(file_path):
#         return "Not found", 404
#     directory = os.path.dirname(file_path)
#     filename = os.path.basename(file_path)
#     return send_from_directory(directory, filename)

# @app.route('/api/db/clear', methods=['POST'])
# def api_db_clear():
#     try:
#         db = get_db_connection()
#         cursor = db.cursor()
#         cursor.execute("TRUNCATE TABLE audio_features")
#         db.commit()
#         cursor.close()
#         db.close()
#         return jsonify({"message": "Database cleared successfully"})
#     except Exception as e:
#         return jsonify({"error": str(e)}), 500

# if __name__ == '__main__':
#     import sys
#     sys.stdout.reconfigure(encoding='utf-8', errors='replace')
#     print("Animal Sound Retrieval System")
#     print("=" * 40)
#     ensure_database_exists()
#     print(f"Animal Sound Directory: {ANIMAL_SOUND_DIR}")
#     print("Starting server at http://localhost:5001")
#     app.run(debug=True, host='0.0.0.0', port=5001)


# import os
# import io
# import json
# import base64
# import warnings
# import tempfile
# import threading

# import librosa
# import numpy as np
# import pandas as pd
# import soundfile as sf
# import matplotlib
# matplotlib.use('Agg')  # Non-interactive backend for server use
# import matplotlib.pyplot as plt
# import mysql.connector

# from flask import Flask, request, jsonify, render_template, send_from_directory
# from scipy.signal import butter, lfilter
# from scipy.spatial import distance
# from sklearn.preprocessing import StandardScaler, MinMaxScaler
# from werkzeug.utils import secure_filename

# from pre_processing import clean_audio_signal
# from extract_audio_features import get_features

# from config import BASE_DIR, ANIMAL_SOUND_DIR, SR, DB_CONFIG, ANIMAL_EMOJI
# from database import get_db_connection, ensure_database_exists, get_db_stats
# import indexer

# app = Flask(__name__)
# app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max upload



# def get_waveform_b64(y, sr, title="Waveform"):
#     """Generate waveform plot and return as base64 string."""
#     fig, ax = plt.subplots(figsize=(8, 2.5), facecolor='#0a0f1e')
#     ax.set_facecolor('#0a0f1e')
#     times = np.linspace(0, len(y) / sr, len(y))
#     ax.plot(times, y, color='#6366f1', linewidth=0.8, alpha=0.9)
#     ax.fill_between(times, y, alpha=0.3, color='#818cf8')
#     ax.set_title(title, color='#e2e8f0', fontsize=11, pad=8)
#     ax.set_xlabel("Time (s)", color='#94a3b8', fontsize=9)
#     ax.set_ylabel("Amplitude", color='#94a3b8', fontsize=9)
#     ax.tick_params(colors='#64748b', labelsize=8)
#     for spine in ax.spines.values():
#         spine.set_edgecolor('#1e293b')
#     ax.grid(True, alpha=0.15, color='#334155')
#     plt.tight_layout(pad=0.5)
#     buf = io.BytesIO()
#     plt.savefig(buf, format='png', dpi=100, bbox_inches='tight', facecolor='#0a0f1e')
#     plt.close(fig)
#     buf.seek(0)
#     return base64.b64encode(buf.read()).decode('utf-8')

# def get_spectrogram_b64(y, sr):
#     """Generate mel spectrogram and return as base64."""
#     fig, ax = plt.subplots(figsize=(8, 3), facecolor='#0a0f1e')
#     ax.set_facecolor('#0a0f1e')
#     S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64)
#     S_db = librosa.power_to_db(S, ref=np.max)
#     img = librosa.display.specshow(S_db, sr=sr, x_axis='time', y_axis='mel',
#                                     ax=ax, cmap='magma')
#     fig.colorbar(img, ax=ax, format='%+2.0f dB', label='dB')
#     ax.set_title("Mel Spectrogram", color='#e2e8f0', fontsize=11, pad=8)
#     ax.set_xlabel("Time (s)", color='#94a3b8', fontsize=9)
#     ax.set_ylabel("Frequency (Hz)", color='#94a3b8', fontsize=9)
#     ax.tick_params(colors='#64748b', labelsize=8)
#     for spine in ax.spines.values():
#         spine.set_edgecolor('#1e293b')
#     plt.tight_layout(pad=0.5)
#     buf = io.BytesIO()
#     plt.savefig(buf, format='png', dpi=100, bbox_inches='tight', facecolor='#0a0f1e')
#     plt.close(fig)
#     buf.seek(0)
#     return base64.b64encode(buf.read()).decode('utf-8')

# def get_comparison_chart_b64(query_scaled, top_results_scaled, top_labels):
#     """Generate feature comparison chart."""
#     feat_labels = [f'M{i+1}' for i in range(13)] + [f'S{i+1}' for i in range(13)] + \
#                   ['Cen_m', 'Cen_s', 'Rol_m', 'Rol_s', 'Bnd_m', 'Bnd_s', 'ZCR_m', 'ZCR_s']
    
#     fig, ax = plt.subplots(figsize=(14, 4.5), facecolor='#0a0f1e')
#     ax.set_facecolor('#0a0f1e')
    
#     x = np.arange(len(feat_labels))
#     ax.plot(x, query_scaled, color='#6366f1', marker='o', linestyle='-',
#             linewidth=2.5, markersize=5, label='Query', zorder=5)
    
#     palette = ['#f43f5e', '#10b981', '#f59e0b', '#06b6d4', '#8b5cf6']
#     markers = ['s', '^', 'D', 'v', 'P']
    
#     for i, (vec, lbl) in enumerate(zip(top_results_scaled, top_labels)):
#         emoji = ANIMAL_EMOJI.get(lbl, "")
#         color = palette[i % len(palette)]
#         marker = markers[i % len(markers)]
#         ax.plot(x, vec, color=color, marker=marker,
#                 linestyle='--', linewidth=1.5, markersize=4, alpha=0.8,
#                 label=f'Top {i+1}: {lbl} {emoji}')
    
#     ax.set_xticks(x)
#     ax.set_xticklabels(feat_labels, rotation=90, fontsize=7, color='#64748b')
#     ax.tick_params(axis='y', colors='#64748b', labelsize=8)
#     ax.set_title("Feature Vector Comparison: Query vs Top Results", color='#e2e8f0', fontsize=12, pad=10)
#     ax.legend(loc='upper right', fontsize=8, facecolor='#1e293b',
#               edgecolor='#334155', labelcolor='#e2e8f0', framealpha=0.9)
#     ax.grid(True, alpha=0.12, color='#334155')
#     for spine in ax.spines.values():
#         spine.set_edgecolor('#1e293b')
#     plt.tight_layout(pad=0.5)
#     buf = io.BytesIO()
#     plt.savefig(buf, format='png', dpi=100, bbox_inches='tight', facecolor='#0a0f1e')
#     plt.close(fig)
#     buf.seek(0)
#     return base64.b64encode(buf.read()).decode('utf-8')

# # FLASK ROUTES

# @app.route('/')
# def index():
#     return render_template('index.html')

# @app.route('/api/stats')
# def api_stats():
#     return jsonify(get_db_stats())

# @app.route('/api/index/start', methods=['POST'])
# def api_index_start():
#     if indexer.indexing_status.get("running"):
#         return jsonify({"error": "Indexing already in progress"}), 400
    
#     data = request.get_json(silent=True) or {}
#     base_dir = data.get("base_dir", ANIMAL_SOUND_DIR)
    
#     if not os.path.exists(base_dir):
#         return jsonify({"error": f"Directory not found: {base_dir}"}), 400
    
#     thread = threading.Thread(target=indexer.run_indexing, args=(base_dir,))
#     thread.daemon = True
#     thread.start()
#     return jsonify({"message": "Indexing started", "base_dir": base_dir})

# @app.route('/api/index/status')
# def api_index_status():
#     return jsonify(indexer.indexing_status)

# @app.route('/api/search', methods=['POST'])
# def api_search():
#     if 'audio' not in request.files:
#         return jsonify({"error": "No audio file provided"}), 400
    
#     file = request.files['audio']
#     if file.filename == '':
#         return jsonify({"error": "No file selected"}), 400
    
#     top_k = int(request.form.get('top_k', 5))
#     alpha = float(request.form.get('alpha', 0.5))  # Không dùng nữa nhưng giữ để không lỗi Frontend
    
#     tmp_path = None
#     try:
#         suffix = os.path.splitext(secure_filename(file.filename))[1] or '.wav'
#         with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
#             file.save(tmp.name)
#             tmp_path = tmp.name
        
#         # 1. TIỀN XỬ LÝ AUDIO ĐẦU VÀO (Bỏ giới hạn 5s, max 15s)
#         y_raw, sr_raw = librosa.load(tmp_path, sr=SR)
#         y_clean = clean_audio_signal(y_raw, SR, max_duration=15.0)
        
#         # 2. TẢI TOÀN BỘ CƠ SỞ DỮ LIỆU LÊN PANDAS
#         # [FIX]: Dùng cursor.fetchall() để không bị lỗi cảnh báo UserWarning của Pandas
#         db = get_db_connection()
#         cursor = db.cursor(dictionary=True)
#         cursor.execute("SELECT * FROM audio_features")
#         rows = cursor.fetchall()
#         df = pd.DataFrame(rows)
#         cursor.close()
#         db.close()
        
#         if df.empty:
#             return jsonify({"error": "Database is empty. Please index audio files first."}), 400
        
#         # Tự động lấy các cột đặc trưng (an toàn hơn việc fix cứng cột 4)
#         feature_cols = [c for c in df.columns if c not in ['id', 'file_path', 'window_index', 'label']]
#         db_matrix = df[feature_cols].values
        
#         # Chuẩn hóa Z-score toàn cục dựa trên dữ liệu DB
#         scaler = StandardScaler()
#         db_scaled = scaler.fit_transform(db_matrix)
        
#         # =======================================================
#         # KỸ THUẬT PHÂN TẦNG: ĐÁNH TRỌNG SỐ CHO CÁC LAYER
#         # =======================================================
#         # 26 chiều MFCC (Layer 3 - Identity): Trọng số 0.7 (70%)
#         # 6 chiều Spectral (Layer 2 - Perceptual): Trọng số 0.2 (20%)
#         # 2 chiều ZCR (Layer 1 - Physical): Trọng số 0.1 (10%)
#         weights = np.array([0.7]*26 + [0.2]*6 + [0.1]*2)
#         db_scaled = db_scaled * weights
        
#         # 3. TRÍCH XUẤT CỬA SỔ CHO FILE QUERY
#         WINDOW_SEC = 1.0
#         HOP_SEC = 0.5
#         window_samples = int(WINDOW_SEC * SR)
#         hop_samples = int(HOP_SEC * SR)
        
#         # ========================================================
#         # [FIX LỖI 400]: XỬ LÝ FILE ÂM THANH QUÁ NGẮN (< 1 GIÂY)
#         # ========================================================
#         if len(y_clean) < window_samples:
#             # Tự động chèn khoảng lặng vào 2 đầu cho đủ 1 cửa sổ
#             y_clean = librosa.util.pad_center(y_clean, size=window_samples)
        
#         start_sample = 0
#         query_windows_scaled = []
        
#         # Sinh biểu đồ cho Frontend (chỉ lấy cửa sổ đầu tiên để vẽ so sánh)
#         first_query_vector = None 
        
#         while start_sample + window_samples <= len(y_clean):
#             y_segment = y_clean[start_sample : start_sample + window_samples]
#             q_vec = get_features(y_segment, SR)
            
#             if q_vec is not None and len(q_vec) == 34:
#                 if first_query_vector is None:
#                     first_query_vector = q_vec
                    
#                 # Chuẩn hóa và nhân trọng số giống như DB
#                 q_scaled = scaler.transform(q_vec.reshape(1, -1))[0]
#                 q_scaled = q_scaled * weights
#                 query_windows_scaled.append(q_scaled)
                
#             start_sample += hop_samples
            
#         if not query_windows_scaled:
#             return jsonify({"error": "Audio quá ngắn, không đủ trích xuất 1 cửa sổ."}), 400

#         # =======================================================
#         # SO KHỚP VÀ TÍNH ĐIỂM TRUNG BÌNH (AVERAGE POOLING)
#         # =======================================================
#         from collections import defaultdict
#         file_scores = defaultdict(list)
        
#         # Duyệt qua từng cửa sổ nhỏ của file âm thanh người dùng tải lên
#         for q_scaled in query_windows_scaled:
#             # Tính khoảng cách Cosine từ cửa sổ Query này tới TOÀN BỘ cửa sổ trong DB
#             cosine_dists = np.array([distance.cosine(q_scaled, row) for row in db_scaled])
            
#             # Gán điểm vào dataframe để dễ gom nhóm
#             df['_temp_dist'] = cosine_dists
            
#             # Với cửa sổ query này, tìm ra cửa sổ giống nhất của TỪNG file trong DB
#             best_matches = df.groupby('file_path')['_temp_dist'].min()
            
#             # Lưu lại điểm số
#             for filepath, dist in best_matches.items():
#                 file_scores[filepath].append(dist)

#         # 4. TỔNG HỢP KẾT QUẢ CUỐI CÙNG
#         results = []
#         top_scaled_vecs = []
#         top_labels = []
        
#         for filepath, dist_list in file_scores.items():
#             # Điểm của file = Trung bình cộng điểm của các cửa sổ
#             avg_dist = np.mean(dist_list) 
#             similarity = max(0.0, 1.0 - avg_dist)
            
#             # Lấy label từ file path (vì 1 file có chung 1 label)
#             label = df[df['file_path'] == filepath]['label'].iloc[0]
            
#             results.append({
#                 "label": label,
#                 "emoji": ANIMAL_EMOJI.get(label, "🔊"),
#                 "file_path": filepath,
#                 "file_name": os.path.basename(filepath),
#                 "hybrid_score": round(float(avg_dist), 4),
#                 "similarity": round(float(similarity) * 100, 1)
#             })
            
#         # Sắp xếp kết quả (Khoảng cách nhỏ nhất -> Lên Top 1)
#         results.sort(key=lambda x: x['hybrid_score'])
#         top_results = results[:top_k]
        
#         # Đánh lại rank và lấy dữ liệu vẽ biểu đồ
#         for idx, res in enumerate(top_results):
#             res["rank"] = idx + 1
#             # Lấy bừa 1 vector của file top này (cửa sổ đầu tiên) để vẽ chart cho Frontend
#             top_window = df[df['file_path'] == res['file_path']].iloc[0]
#             idx_in_db = top_window.name
#             top_scaled_vecs.append(db_scaled[idx_in_db])
#             top_labels.append(res['label'])

#         # 5. SINH BIỂU ĐỒ (Giữ nguyên như cũ)
#         waveform_raw_b64 = get_waveform_b64(y_raw, sr_raw, "Original Waveform")
#         waveform_clean_b64 = get_waveform_b64(y_clean, SR, "Processed Waveform")
#         spectrogram_b64 = get_spectrogram_b64(y_clean, SR)
        
#         query_plot_vector = scaler.transform(first_query_vector.reshape(1, -1))[0] * weights
#         comparison_b64 = get_comparison_chart_b64(query_plot_vector, top_scaled_vecs, top_labels)
        
#         return jsonify({
#             "results": top_results,
#             "query_features": {
#                 "mfcc_mean": [round(float(v), 3) for v in first_query_vector[:13]],
#                 "centroid_mean": round(float(first_query_vector[26]), 2),
#                 "zcr_mean": round(float(first_query_vector[32]), 5),
#             },
#             "charts": {
#                 "waveform_raw": waveform_raw_b64,
#                 "waveform_clean": waveform_clean_b64,
#                 "spectrogram": spectrogram_b64,
#                 "comparison": comparison_b64,
#             },
#             "db_total": len(df),
#         })
    
#     except Exception as e:
#         import traceback
#         return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500
    
#     finally:
#         if tmp_path and os.path.exists(tmp_path):
#             os.remove(tmp_path)

# @app.route('/api/play')
# def play_audio():
#     file_path = request.args.get('path')
#     if not file_path or not os.path.exists(file_path):
#         return "Not found", 404
#     directory = os.path.dirname(file_path)
#     filename = os.path.basename(file_path)
#     return send_from_directory(directory, filename)

# @app.route('/api/db/clear', methods=['POST'])
# def api_db_clear():
#     try:
#         db = get_db_connection()
#         cursor = db.cursor()
#         cursor.execute("TRUNCATE TABLE audio_features")
#         db.commit()
#         cursor.close()
#         db.close()
#         return jsonify({"message": "Database cleared successfully"})
#     except Exception as e:
#         return jsonify({"error": str(e)}), 500

# if __name__ == '__main__':
#     import sys
#     sys.stdout.reconfigure(encoding='utf-8', errors='replace')
#     print("Animal Sound Retrieval System")
#     print("=" * 40)
#     ensure_database_exists()
#     print(f"Animal Sound Directory: {ANIMAL_SOUND_DIR}")
#     print("Starting server at http://localhost:5001")
#     app.run(debug=True, host='0.0.0.0', port=5001)
