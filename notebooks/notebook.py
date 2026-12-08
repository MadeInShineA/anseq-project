import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Classifying physical activities from smartphone acceleration

    Applied Machine Learning for Real-World Data (AML)

    **Pipeline:** `time series -> windowing -> features -> dimensionality reduction (PCA, t-SNE, UMAP) -> classification (KNN, Random Forest, ANN)`

    ---
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Overview

    1. Acceleration is recorded with **Phyphox** and exported as CSV.
    2. The raw time series are visualised and inspected.
    3. The continuous signals are split into **windows**.
    4. **Time-domain and frequency-domain features** are extracted from each window.
    5. The high-dimensional features are explored with **PCA, t-SNE and UMAP**.
    6. A **random baseline**, **KNN**, a **Random Forest** and an **ANN (MLP)** are trained and compared.
    7. The models are evaluated with a **leave-one-session-out** cross-validation, scored with the **Matthews correlation coefficient (MCC)** and the macro F1, and their performance is interpreted.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Imports
    """)
    return


@app.cell
def _():
    import os
    from pathlib import Path

    import numpy as np
    import pandas as pd
    from matplotlib import pyplot as plt
    from sklearn.decomposition import PCA
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.manifold import TSNE
    from sklearn.metrics import (
        ConfusionMatrixDisplay,
        classification_report,
        confusion_matrix,
        f1_score,
        matthews_corrcoef,
    )
    from sklearn.model_selection import (
        GridSearchCV,
        GroupKFold,
        cross_val_score,
        train_test_split,
    )
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    # '%matplotlib inline' command supported automatically in marimo
    return (
        ConfusionMatrixDisplay,
        GridSearchCV,
        KNeighborsClassifier,
        MLPClassifier,
        PCA,
        RandomForestClassifier,
        StandardScaler,
        TSNE,
        classification_report,
        confusion_matrix,
        f1_score,
        make_pipeline,
        matthews_corrcoef,
        np,
        os,
        pd,
        plt,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Read raw data for each activity
    """)
    return


@app.cell
def _(mo, os, pd):
    # Layout: data/<activity>/<session>/Raw Data.csv (one sub-folder per recording session)
    base_dir = mo.notebook_dir().parent / "data"
    excluded_activities = []

    def _read_phyphox(path):
        _df = pd.read_csv(path, sep=",")
        if "Time (s)" not in _df.columns:  # some exports are tab-separated
            _df = pd.read_csv(path, sep="\t")
        return _df.set_index("Time (s)")

    _found = {}  # (activity, session) -> dataframe
    for _activity in sorted(os.listdir(base_dir)):
        _activity_dir = base_dir / _activity
        if (
            not _activity_dir.is_dir()
            or _activity.startswith(".")
            or _activity in excluded_activities
        ):
            continue
        for _session in sorted(os.listdir(_activity_dir)):
            _csv = _activity_dir / _session / "Raw Data.csv"
            if _csv.is_file():
                _found[(_activity, _session)] = _read_phyphox(_csv)

    sessions = sorted({_s for _, _s in _found})
    _activities = sorted({_a for _a, _ in _found})
    # Leave-one-session-out needs every activity in every session: an activity missing from a
    # session could never be predicted when that session is the test set.
    labels = [
        _a for _a in _activities if all((_a, _s) in _found for _s in sessions)
    ]
    skipped_activities = sorted(set(_activities) - set(labels))
    for _a in skipped_activities:
        _missing = [_s for _s in sessions if (_a, _s) not in _found]
        print(
            f"Warning: '{_a}' has no recording in session(s) {_missing}. Skipping it."
        )
    recordings = {_k: _v for _k, _v in _found.items() if _k[0] in labels}

    print("Sessions:", sessions)
    print("Activities:", labels)
    print("\nChannels:", list(next(iter(recordings.values())).columns))
    return labels, recordings, sessions, skipped_activities


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Visualisation of the dataframe
    """)
    return


@app.cell
def _(recordings):
    for key, dataset in recordings.items():
        dataset.sort_values(by="Time (s)", inplace=True)
    return


@app.cell
def _(labels, recordings, sessions):
    print(f"{labels[0]}, session {sessions[0]}:")
    recordings[(labels[0], sessions[0])].head()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1) Data visualisation
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### Plot 1: Accelerations for one activity
    """)
    return


@app.cell
def _(plt, recordings, sessions):
    activity_of_interest = "subway"
    _columns = next(iter(recordings.values())).columns
    _colors = ["blue", "orange", "green", "red"]
    # One row per channel, one column per session
    _fig, axs = plt.subplots(
        len(_columns),
        len(sessions),
        figsize=(8 * len(sessions), 8),
        sharey=True,
        squeeze=False,
    )
    for _j, _session in enumerate(sessions):
        _data_df = recordings[(activity_of_interest, _session)]
        for _i, (column, color) in enumerate(zip(_columns, _colors)):
            axs[_i, _j].plot(
                _data_df.index, _data_df[column], label=column, color=color
            )
            axs[_i, _j].set_ylabel("(m/s^2)")
            axs[_i, _j].legend(loc="upper right")
            axs[_i, _j].grid(True)
        axs[0, _j].set_title(f"Session {_session}")
        axs[-1, _j].set_xlabel("Time (s)")
    plt.suptitle("Acceleration vs Time. " + activity_of_interest)
    plt.tight_layout()
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### Plot 2: One acceleration channel for all activities
    """)
    return


@app.cell
def _(labels, plt, recordings, sessions):
    measurement_of_interest = (
        "Linear Acceleration x (m/s^2)"  # one of the channels above
    )
    # One row per activity, one column per session
    _fig, axes = plt.subplots(
        len(labels),
        len(sessions),
        figsize=(8 * len(sessions), 2 * len(labels)),
        sharey=True,
        squeeze=False,
    )
    for _i, activity in enumerate(labels):
        for _j, _session in enumerate(sessions):
            _data_df = recordings[(activity, _session)]
            ax = axes[_i, _j]
            ax.plot(
                _data_df.index,
                _data_df[measurement_of_interest],
                color="purple",
            )
            ax.set_title(f"{activity} (session {_session})")
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Acceleration (m/s^2)")
            ax.grid(True)
    _fig.suptitle(measurement_of_interest + " for all activities", fontsize=16)
    plt.tight_layout()
    plt.show()
    return


@app.cell
def _():
    trim_seconds = 5
    return (trim_seconds,)


@app.cell
def _(mo, trim_seconds):
    mo.md(f"""
    Remove the first and last {trim_seconds} seconds of each recording to avoid noise and transitions between activities.
    """)
    return


@app.cell
def _(recordings, trim_seconds):
    # Build new dataframes instead of modifying `recordings` in place
    recordings_cleaned = {
        _label: _df[
            (_df.index >= _df.index.min() + trim_seconds)
            & (_df.index <= _df.index.max() - trim_seconds)
        ].copy()
        for _label, _df in recordings.items()
    }
    return (recordings_cleaned,)


@app.cell(hide_code=True)
def _(duration_seconds, mo, overlap_seconds):
    mo.md(rf"""
    ## 2) Windowing

    A classifier cannot consume a full recording directly, so each recording is split into
    short **windows** with a small **overlap**. Each window becomes one data point, labelled with
    the activity name.

    Shorter windows give more data points but noisier features, while longer windows give more stable
    features but fewer samples.

    - **Window length: {duration_seconds} s.** Long enough to contain several cycles of the periodic activities
      (violin strokes, steps) while keeping enough windows per activity.
    - **Overlap: {overlap_seconds} s** ({100 * overlap_seconds / duration_seconds:.0f} % of the window length). Overlapping windows share samples, so
      neighbouring windows are almost identical. Windows never span two recordings, and the
      evaluation holds out whole sessions (section 6.0), so overlap cannot leak between train and
      test.
    """)
    return


@app.cell
def _(np, recordings_cleaned):
    duration_seconds = 1.0
    overlap_seconds = 0.5
    if duration_seconds <= 0 or not 0 <= overlap_seconds < duration_seconds:
        raise ValueError(
            "Choose a positive duration and an overlap between 0 and the window length."
        )
    n_sec_recordings = {}
    sampling_frequencies = {}  # one sampling frequency per recording
    for _label, df in recordings_cleaned.items():
        _fs = 1 / np.mean(np.diff(df.index.values))
        sampling_frequencies[_label] = _fs
        rows_per_window = int(duration_seconds * _fs)
        step = max(1, rows_per_window - int(round(overlap_seconds * _fs)))
        values = df.values
        starts = range(0, len(values) - rows_per_window + 1, step)
        if rows_per_window < 1 or len(starts) == 0:
            raise ValueError(
                f"Recording {_label!r} is too short for this window size."
            )
        n_sec_recordings[_label] = np.stack(
            [values[start : start + rows_per_window] for start in starts],
            axis=2,
        )
        print(
            f"{_label[0]} (session {_label[1]}): {n_sec_recordings[_label].shape} @ {_fs:.1f} Hz"
        )  # Shape: [rows/window, channels, number of windows]
    return (
        duration_seconds,
        n_sec_recordings,
        overlap_seconds,
        sampling_frequencies,
    )


@app.cell(hide_code=True)
def _(feature_names, frequency_bands, mo, recordings):
    _channels = [
        c.split(" (")[0] for c in next(iter(recordings.values())).columns
    ]
    _n_ch = len(_channels)
    _k = len(feature_names) // _n_ch
    _bands = ", ".join(f"{lo:g}–{hi:g} Hz" for lo, hi in frequency_bands)
    mo.md(rf"""
    ## 3) Feature extraction

    Each window is summarised by a compact **feature vector**. Each window contains
    **{_n_ch} channels**: {", ".join(f"**{c}**" for c in _channels)}. Every feature is computed
    **for each channel**, so with *k* = {_k} features the vector has {_n_ch} × {_k} =
    {len(feature_names)} values per window.

    **Time-domain features:** mean, standard deviation, min, max, skewness, kurtosis, peak to peak.

    **Frequency-domain features** (Welch power spectral density, computed with the sampling
    frequency of each recording): dominant frequency, spectral centroid, spectral entropy, and the
    power in the {_bands} bands.

    The **dominant frequency** is expected to be the most discriminative feature, as it captures
    the main rhythm that characterises each activity.
    """)
    return


@app.cell
def _():
    from scipy.signal import welch
    from scipy.stats import kurtosis, skew

    # Frequency bands (Hz) of the band-power features. The last band includes its upper edge.
    # Adjust them if your activities have different main frequencies.
    frequency_bands = [(0.5, 3.0), (3.0, 8.0), (8.0, 15.0)]
    return frequency_bands, kurtosis, skew, welch


@app.cell
def _(
    frequency_bands,
    kurtosis,
    n_sec_recordings,
    np,
    sampling_frequencies,
    skew,
    welch,
):
    def extract_window_features(X, fs):
        """
        X: np.array of shape [n_samples, n_channels, n_windows]
        Returns:
            F: np.array of shape [n_windows, n_features]
            names: list of feature names
        """
        n_samples, n_channels, n_windows = X.shape
        eps = 1e-12

        feats = []
        names = []

        def add(name, arr_wc):
            # arr_wc has shape [n_windows, n_channels]
            feats.append(arr_wc)
            for c in range(n_channels):
                names.append(f"{name}_ch{c}")

        # ---------- Time-domain features ----------
        add("mean", np.mean(X, axis=0).T)
        add("std", np.std(X, axis=0).T)
        add("min", np.min(X, axis=0).T)
        add("max", np.max(X, axis=0).T)

        # Higher-order statistics
        sk = np.empty((n_windows, n_channels))
        ku = np.empty((n_windows, n_channels))
        pk = np.empty((n_windows, n_channels))
        for w in range(n_windows):
            for c in range(n_channels):
                x = X[:, c, w]
                sk[w, c] = skew(x)
                ku[w, c] = kurtosis(x)
                pk[w, c] = np.max(x) - np.min(x)
        add("skewness", sk)
        add("kurtosis", ku)
        add("peak_to_peak", pk)

        # ---------- Frequency-domain features ----------
        dom_f = np.empty((n_windows, n_channels))
        spec_centroid = np.empty((n_windows, n_channels))
        spec_entropy = np.empty((n_windows, n_channels))
        band_power = np.empty((len(frequency_bands), n_windows, n_channels))

        nperseg = min(n_samples, 256)
        for w in range(n_windows):
            x = X[:, :, w]  # [n_samples, n_channels]
            f, P = welch(x, fs=fs, axis=0, nperseg=nperseg)
            P = P + eps
            Pn = P / np.sum(P, axis=0, keepdims=True)

            # Ignore DC for dominant frequency
            dom_idx = np.argmax(P[1:, :], axis=0) + 1
            dom_f[w, :] = f[dom_idx]

            spec_centroid[w, :] = np.sum(f[:, None] * Pn, axis=0)
            spec_entropy[w, :] = -np.sum(Pn * np.log(Pn), axis=0) / np.log(
                len(f)
            )

            for b, (lo, hi) in enumerate(frequency_bands):
                is_last = b == len(frequency_bands) - 1
                mask = (f >= lo) & ((f <= hi) if is_last else (f < hi))
                band_power[b, w, :] = np.sum(P[mask, :], axis=0)

        add("dominant_freq", dom_f)
        add("spectral_centroid", spec_centroid)
        add("spectral_entropy", spec_entropy)
        for b, (lo, hi) in enumerate(frequency_bands):
            add(f"power_{lo:g}_{hi:g}Hz", band_power[b])

        F = np.concatenate(feats, axis=1)
        return F, names

    features = {}
    feature_names = None

    for _label, X in n_sec_recordings.items():
        F, names = extract_window_features(X, sampling_frequencies[_label])

        features[_label] = F
        if feature_names is None:
            feature_names = names

        print(_label, features[_label].shape)
    return feature_names, features


@app.cell(hide_code=True)
def _(
    frequency_bands,
    kurtosis,
    labels,
    mo,
    n_sec_recordings,
    np,
    plt,
    sampling_frequencies,
    sessions,
    skew,
    welch,
):
    import base64 as _base64
    import io as _io

    # The illustrations use the windows of a single session (one recording per activity)
    _illus_session = sessions[0]
    _wins = {_a: n_sec_recordings[(_a, _illus_session)] for _a in labels}
    _fss = {_a: sampling_frequencies[(_a, _illus_session)] for _a in labels}

    # Illustrate skewness, kurtosis, peak to peak and each frequency-domain feature
    # on real windows (absolute acceleration channel)
    _abs_ch = 3

    def _window_psd(label):
        _X = _wins[label]
        _x = _X[
            :, _abs_ch, _X.shape[2] // 2
        ]  # window in the middle of the recording
        _f, _P = welch(_x, fs=_fss[label], nperseg=min(_X.shape[0], 256))
        return _f, _P + 1e-12

    def _to_img(fig):
        _buf = _io.BytesIO()
        fig.savefig(_buf, format="png", dpi=100, bbox_inches="tight")
        plt.close(fig)
        return f'<img src="data:image/png;base64,{_base64.b64encode(_buf.getvalue()).decode()}" width="380">'

    # Every illustration compares two activities: the one with the lowest and the one with the
    # highest value of the feature (window in the middle of each recording).
    _pair_colors = ["tab:blue", "tab:orange"]

    def _two_panels(sharey=False):
        return plt.subplots(
            2, 1, figsize=(4.8, 4.2), sharex=True, sharey=sharey
        )

    def _psd_extremes(stat):
        """Activities with the lowest and highest value of `stat(f, P)`."""
        _order = sorted(_wins, key=lambda _l: stat(*_window_psd(_l)))
        return _order[0], _order[-1]

    def _value_box(ax, text, color):
        ax.text(
            0.98,
            0.92,
            text,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            bbox=dict(
                boxstyle="round",
                facecolor="white",
                alpha=0.85,
                edgecolor=color,
            ),
        )

    def _window_signal(label):
        _X = _wins[label]
        _x = _X[:, _abs_ch, _X.shape[2] // 2]
        return np.arange(len(_x)) / _fss[label], _x

    def _extremes(stat):
        """Activities with the lowest and highest value of `stat` (middle window)."""
        _order = sorted(_wins, key=lambda _l: stat(_window_signal(_l)[1]))
        return _order[0], _order[-1]

    _rows = []

    # Skewness: histogram of the values, mean vs median
    _fig, _axes = plt.subplots(2, 1, figsize=(4.8, 4.2), sharex=False)
    for _ax, _label, _color in zip(
        _axes, _extremes(skew), ["tab:blue", "tab:orange"]
    ):
        _x = _window_signal(_label)[1]
        _ax.hist(_x, bins=40, color=_color, alpha=0.85)
        _ax.axvline(
            np.mean(_x),
            color="black",
            linestyle="--",
            linewidth=1.2,
            label="mean",
        )
        _ax.axvline(
            np.median(_x),
            color="red",
            linestyle=":",
            linewidth=1.5,
            label="median",
        )
        _ax.set_title(
            f"{_label}: skewness = {skew(_x):.2f}",
            fontsize=10,
            color=_color,
            fontweight="bold",
        )
        _ax.set_ylabel("Number of\nsamples")
        _ax.grid(True, alpha=0.4)
        _ax.legend(fontsize=7)
    _axes[-1].set_xlabel("Absolute acceleration (m/s^2)")
    _fig.tight_layout()
    _rows.append(
        (
            "Skewness",
            _to_img(_fig),
            "How lopsided the distribution of the values is: close to 0 when symmetric, large and positive when there is a long tail of high values (mean pulled away from the median).",
        )
    )

    # Kurtosis: smooth signal vs signal with rare large spikes
    _fig, _axes = plt.subplots(2, 1, figsize=(4.8, 4.2), sharex=True)
    for _ax, _label, _color in zip(
        _axes, _extremes(kurtosis), ["tab:blue", "tab:orange"]
    ):
        _t, _x = _window_signal(_label)
        _ax.plot(_t, _x, color=_color, linewidth=1)
        _ax.axhspan(
            np.mean(_x) - 3 * np.std(_x),
            np.mean(_x) + 3 * np.std(_x),
            color="grey",
            alpha=0.2,
            label="mean ± 3 std",
        )
        _ax.set_title(
            f"{_label}: kurtosis = {kurtosis(_x):.2f}",
            fontsize=10,
            color=_color,
            fontweight="bold",
        )
        _ax.set_ylabel("Acceleration\n(m/s^2)")
        _ax.grid(True, alpha=0.4)
        _ax.legend(fontsize=7, loc="upper right")
    _axes[-1].set_xlabel("Time in the window (s)")
    _fig.tight_layout()
    _rows.append(
        (
            "Kurtosis",
            _to_img(_fig),
            "How much of the signal comes from rare extreme peaks: around 0 or below for a smooth, regular signal, high when short spikes stick out far from the rest (outside the grey band). scipy returns the excess kurtosis, so a normal distribution gives 0.",
        )
    )

    # Peak to peak
    _fig, _axes = _two_panels(sharey=True)
    for _ax, _label, _color in zip(_axes, _extremes(np.ptp), _pair_colors):
        _t, _x = _window_signal(_label)
        _ax.plot(_t, _x, color=_color, linewidth=1)
        _ax.axhline(_x.max(), color="red", linestyle="--", linewidth=1)
        _ax.axhline(_x.min(), color="green", linestyle="--", linewidth=1)
        _tx = _t[len(_t) // 2]
        _ax.annotate(
            "",
            xy=(_tx, _x.max()),
            xytext=(_tx, _x.min()),
            arrowprops=dict(arrowstyle="<->", color="black", linewidth=1.5),
        )
        _ax.set_title(
            f"{_label}: peak to peak = {np.ptp(_x):.1f} m/s^2",
            fontsize=10,
            color=_color,
            fontweight="bold",
        )
        _ax.set_ylabel("Acceleration\n(m/s^2)")
        _ax.grid(True, alpha=0.4)
    _axes[-1].set_xlabel("Time in the window (s)")
    _fig.tight_layout()
    _rows.append(
        (
            "Peak to peak",
            _to_img(_fig),
            "The full range of the signal in the window (max − min, between the dashed lines): how violent the strongest movement is.",
        )
    )

    # Dominant frequency
    def _fdom(f, P):
        return f[np.argmax(P[1:]) + 1]  # ignore the constant (0 Hz) component

    _fig, _axes = _two_panels()
    for _ax, _label, _color in zip(_axes, _psd_extremes(_fdom), _pair_colors):
        _f, _P = _window_psd(_label)
        _ax.plot(_f, _P, color=_color, linewidth=1.5)
        _ax.axvline(_fdom(_f, _P), color="red", linestyle="--", linewidth=1.2)
        _ax.set_title(
            f"{_label}: dominant frequency = {_fdom(_f, _P):.2f} Hz",
            fontsize=10,
            color=_color,
            fontweight="bold",
        )
        _ax.set_ylabel("Power spectral\ndensity")
        _ax.grid(True, alpha=0.4)
    _axes[-1].set_xlim(0, 20)
    _axes[-1].set_xlabel("Frequency (Hz)")
    _fig.tight_layout()
    _rows.append(
        (
            "Dominant frequency",
            _to_img(_fig),
            "The highest peak of the spectrum (red line): the main rhythm of the movement.",
        )
    )

    # Spectral centroid
    def _centroid(f, P):
        return np.sum(f * P / P.sum())

    _fig, _axes = _two_panels()
    _cmax = 0
    for _ax, _label, _color in zip(
        _axes, _psd_extremes(_centroid), _pair_colors
    ):
        _f, _P = _window_psd(_label)
        _c = _centroid(_f, _P)
        _cmax = max(_cmax, _c)
        _ax.plot(_f, _P, color=_color, linewidth=1.5)
        _ax.fill_between(_f, 0, _P, color=_color, alpha=0.25)
        _ax.axvline(_c, color="green", linestyle="--", linewidth=1.5)
        _ax.set_title(
            f"{_label}: spectral centroid = {_c:.2f} Hz",
            fontsize=10,
            color=_color,
            fontweight="bold",
        )
        _ax.set_ylabel("Power spectral\ndensity")
        _ax.grid(True, alpha=0.4)
    _axes[-1].set_xlim(0, max(20, _cmax + 5))
    _axes[-1].set_xlabel("Frequency (Hz)")
    _fig.tight_layout()
    _rows.append(
        (
            "Spectral centroid",
            _to_img(_fig),
            "The balance point of the area under the spectrum (green line): low for slow movements, high for fast or vibrating ones.",
        )
    )

    # Spectral entropy: compare the most rhythmic and the most noisy activity
    def _entropy(label):
        _f, _P = _window_psd(label)
        _Pn = _P / _P.sum()
        return _f, _Pn, -np.sum(_Pn * np.log(_Pn)) / np.log(len(_f))

    _by_entropy = sorted(_wins, key=lambda _l: _entropy(_l)[2])
    # One panel per example: the normalised spectrum drawn as bars (share of the power at each
    # frequency) next to a flat spectrum, which is the maximum entropy case (entropy = 1).
    _fig, _axes = plt.subplots(
        2, 1, figsize=(4.8, 4.2), sharex=True, sharey=True
    )
    _cases = [
        (
            _by_entropy[0],
            "tab:blue",
            "LOW entropy: power concentrated\nin a few frequencies (clear rhythm)",
        ),
        (
            _by_entropy[-1],
            "tab:orange",
            "HIGH entropy: power spread over\nmany frequencies (noise-like)",
        ),
    ]
    for _ax, (_label, _color, _text) in zip(_axes, _cases):
        _f, _Pn, _H = _entropy(_label)
        _top3 = np.sort(_Pn)[::-1][:3].sum()
        _ax.bar(_f, _Pn, width=(_f[1] - _f[0]) * 0.9, color=_color, alpha=0.85)
        _ax.axhline(
            1 / len(_f),
            color="black",
            linestyle="--",
            linewidth=1,
            label="flat spectrum (entropy = 1)",
        )
        _ax.set_title(
            f"{_label}: entropy = {_H:.2f}",
            fontsize=10,
            color=_color,
            fontweight="bold",
        )
        _ax.text(
            0.98,
            0.92,
            f"{_text}\ntop 3 frequencies = {100 * _top3:.0f}% of the power",
            transform=_ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.5,
            bbox=dict(
                boxstyle="round",
                facecolor="white",
                alpha=0.85,
                edgecolor=_color,
            ),
        )
        _ax.set_ylabel("Share of\nthe power")
        _ax.grid(True, alpha=0.4)
    _axes[0].legend(fontsize=7, loc="center right")
    _axes[-1].set_xlim(0, 20)
    _axes[-1].set_xlabel("Frequency (Hz)")
    _fig.tight_layout()
    _rows.append(
        (
            "Spectral entropy",
            _to_img(_fig),
            "Low when the power is concentrated in a few peaks, high when it is spread like noise.",
        )
    )

    # Band powers: same y-axis in both panels so the amounts can be compared directly
    for _lo, _hi in frequency_bands:

        def _band_mask(f, lo=_lo, hi=_hi):
            return (f >= lo) & (
                (f < hi) if hi < frequency_bands[-1][1] else (f <= hi)
            )

        def _band_power(f, P, lo=_lo, hi=_hi):
            return P[_band_mask(f, lo, hi)].sum()

        # Log scale: the two activities can differ by several orders of magnitude
        _pair = _psd_extremes(_band_power)
        _floor = (
            min(
                _window_psd(_l)[1][_window_psd(_l)[0] <= 20].min()
                for _l in _pair
            )
            / 2
        )
        _top = (
            max(
                _window_psd(_l)[1][_window_psd(_l)[0] <= 20].max()
                for _l in _pair
            )
            * 2
        )
        _fig, _axes = _two_panels(sharey=True)
        for _ax, _label, _color in zip(_axes, _pair, _pair_colors):
            _f, _P = _window_psd(_label)
            _ax.plot(_f, _P, color=_color, linewidth=1.5)
            _ax.fill_between(
                _f,
                _floor,
                _P,
                where=_band_mask(_f),
                color=_color,
                alpha=0.45,
                interpolate=True,
            )
            _ax.set_yscale("log")
            _ax.set_ylim(_floor, _top)
            _ax.axvspan(_lo, _hi, color="grey", alpha=0.12)
            _ax.set_title(
                f"{_label}", fontsize=10, color=_color, fontweight="bold"
            )
            _value_box(
                _ax,
                f"power {_lo:g}-{_hi:g} Hz = {_band_power(_f, _P):.3g}",
                _color,
            )
            _ax.set_ylabel("Power spectral\ndensity")
            _ax.grid(True, alpha=0.4)
        _axes[-1].set_xlim(0, 20)
        _axes[-1].set_xlabel("Frequency (Hz)")
        _fig.tight_layout()
        _rows.append(
            (
                f"Power between {_lo:g} and {_hi:g} Hz",
                _to_img(_fig),
                "The shaded area under the spectrum inside the grey band: how much of the movement happens at these frequencies (log scale, each grid line is ×10).",
            )
        )

    _table = "".join(
        f"<tr><td style='padding:6px 12px'><b>{_name}</b></td>"
        f"<td style='padding:6px 12px'>{_img}</td>"
        f"<td style='padding:6px 12px;max-width:280px'>{_desc}</td></tr>"
        for _name, _img, _desc in _rows
    )
    mo.Html(
        "<table><thead><tr><th>Feature</th><th>Illustration</th><th>What it shows</th></tr></thead>"
        f"<tbody>{_table}</tbody></table>"
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4) Compilation of a single dataset
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    All windows from all activities and sessions are stacked into a single design matrix
    `data_input` (`n_datapoints x n_features`) with the corresponding integer labels
    `data_output`. For each window we also keep its **session** (`data_session`, used for the
    leave-one-session-out evaluation) and its **position in time** inside its recording
    (`data_position`).
    """)
    return


@app.cell
def _(features, labels, np, sessions):
    label_dict = dict(enumerate(labels))
    _class_of = {_a: _i for _i, _a in label_dict.items()}
    data_input, data_output, data_session, data_position = [], [], [], []
    for (_activity, _session), _F in features.items():
        _n = _F.shape[0]
        data_input.append(_F)
        data_output.append(np.repeat(_class_of[_activity], _n))
        data_session.append(np.repeat(_session, _n))
        data_position.append(
            np.arange(_n)
        )  # windows are stored in temporal order
    data_input = np.vstack(data_input)
    data_output = np.hstack(data_output)
    data_session = np.hstack(data_session)
    data_position = np.hstack(data_position)
    print("Shape of input data:", data_input.shape)
    print("Number of classes:", len(label_dict))
    for _s in sessions:
        print(f"Session {_s}: {np.sum(data_session == _s)} windows")
    return data_input, data_output, data_position, data_session, label_dict


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5) Dimensionality reduction
    """)
    return


@app.cell
def _():
    # Marker for each session in the scatter plots (colour = activity)
    session_markers = ["o", "^", "s", "D", "v", "P", "X"]
    return (session_markers,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 5.1 PCA

    Principal Component Analysis projects the data onto orthogonal directions of maximum
    variance. It is fast and linear, and it tells you how much information (variance) is kept
    when you reduce to two dimensions.
    """)
    return


@app.cell
def _(
    PCA,
    StandardScaler,
    data_input,
    data_output,
    data_session,
    label_dict,
    np,
    plt,
    session_markers,
    sessions,
):
    scaler = StandardScaler()
    data_input_norm = scaler.fit_transform(data_input)

    pca = PCA(n_components=min(data_input_norm.shape))
    results_pca = pca.fit_transform(data_input_norm)

    cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
    n95 = int(np.searchsorted(cumulative_variance, 0.95) + 1)
    print(
        f"The first two components keep {100 * cumulative_variance[1]:.1f}% of the variance."
    )
    print(f"{n95} components are needed to keep 95% of the variance.")

    _colors = plt.cm.rainbow(np.linspace(0, 1, len(label_dict)))

    fig = plt.figure(figsize=(10, 7))
    _ax = fig.add_subplot(111)

    for _i in range(len(label_dict)):
        for _s, _marker in zip(sessions, session_markers):
            _points = results_pca[
                (data_output == _i) & (data_session == _s), :
            ]
            _ax.scatter(
                _points[:, 0],
                _points[:, 1],
                s=12,
                alpha=0.7,
                c=[_colors[_i]],
                marker=_marker,
                label=f"{label_dict[_i]} (s{_s})",
            )

    _ax.set_title("PCA of the window features")
    _ax.set_xlabel("PC 1")
    _ax.set_ylabel("PC 2")
    _ax.legend(fontsize="small", ncol=2)
    fig
    return cumulative_variance, data_input_norm, n95


@app.cell(hide_code=True)
def _(cumulative_variance, mo, n95):
    mo.md(rf"""
    The first two components are kept for visualisation. They explain
    {100 * cumulative_variance[1]:.0f} % of the variance ({n95} components are needed to keep 95 %).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 5.2 t-SNE
    """)
    return


@app.cell
def _(
    TSNE,
    data_input_norm,
    data_output,
    data_session,
    label_dict,
    np,
    plt,
    session_markers,
    sessions,
):
    # Perplexity chosen after trying several values
    perplexity = 10
    tsne = TSNE(
        n_components=2, perplexity=perplexity, random_state=0, init="pca"
    )
    results_tsne = tsne.fit_transform(data_input_norm)
    _colors = plt.cm.rainbow(np.linspace(0, 1, len(label_dict)))
    # Plot the embedding with one colour for each activity.
    plt.figure(figsize=(10, 6))
    for _i in range(len(label_dict)):
        for _s, _marker in zip(sessions, session_markers):
            _points = results_tsne[
                (data_output == _i) & (data_session == _s), :
            ]
            plt.scatter(
                _points[:, 0],
                _points[:, 1],
                s=12,
                alpha=0.7,
                c=[_colors[_i]],
                marker=_marker,
                label=f"{label_dict[_i]} (s{_s})",
            )
    plt.title(f"t-SNE of the window features (perplexity = {perplexity})")
    plt.legend(fontsize="small", ncol=2)
    plt.grid()
    plt.show()
    return (perplexity,)


@app.cell(hide_code=True)
def _(mo, perplexity):
    mo.md(rf"""
    After trying several values, a perplexity of {perplexity} gives the clearest picture.

    - **Hammer and violin** each form one compact cluster that mixes both sessions.
    - **Elevator and subway** form a single shared cluster in which both activities and both
      sessions are mixed. They are very similar by nature (almost nothing happens apart from the
      starts and stops).
    - **Running and side steps** do not share a cluster. They form **four separate islands**, one
      per activity and per session, that never overlap. Within a session the two activities are
      easy to tell apart, but the same activity looks different from one session to the other.

    A few subway windows lie close to the violin cluster. The subway recording contains two stops,
    i.e. two accelerations and two decelerations, which look similar to the violin movement.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 5.3 UMAP
    """)
    return


@app.cell
def _(
    data_input_norm,
    data_output,
    data_session,
    label_dict,
    np,
    plt,
    session_markers,
    sessions,
):
    try:
        import umap
    except ImportError as exc:
        raise ImportError(
            "Install umap-learn with %pip install umap-learn, then rerun this cell."
        ) from exc
    # A fixed random_state makes UMAP single-threaded: set n_jobs=1 explicitly
    reducer = umap.UMAP(
        n_components=2, n_neighbors=15, min_dist=0.1, random_state=0, n_jobs=1
    )
    results_umap = reducer.fit_transform(data_input_norm)
    _colors = plt.cm.rainbow(np.linspace(0, 1, len(label_dict)))
    plt.figure(figsize=(10, 6))
    for _i in range(len(label_dict)):
        for _s, _marker in zip(sessions, session_markers):
            _points = results_umap[
                (data_output == _i) & (data_session == _s), :
            ]
            plt.scatter(
                _points[:, 0],
                _points[:, 1],
                s=12,
                alpha=0.7,
                c=[_colors[_i]],
                marker=_marker,
                label=f"{label_dict[_i]} (s{_s})",
            )
    plt.title("UMAP of the window features")
    plt.legend(fontsize="small", ncol=2)
    plt.grid()
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Comparison of the three methods.**

    - **PCA** is linear: hammer is well separated, while elevator, subway and violin lie along the
      same band. Running and side steps of session 1 share one blob, and those of session 2 lie in
      a separate band, so in PCA they group by session rather than by activity.
    - **t-SNE** separates hammer and violin, keeps elevator and subway in one mixed cluster, and
      splits running and side steps into four islands (one per activity and per session).
    - **UMAP** gives the most compact clusters and shows the same structure as t-SNE.

    The two "difficult" pairs are difficult for different reasons:

    | | Elevator / subway | Running / side steps |
    |---|---|---|
    | **In the projections** | One shared cluster | Four separate islands |
    | **Within a session** | Hard to separate | Easy to separate |
    | **Between sessions** | The same activity looks the same | The same activity looks different |
    | **Expected errors** | The activities are truly similar | The recordings changed between sessions |

    Because the evaluation trains on one session and tests on the other, running and side steps
    are expected to be hard to recognise, even though they look well separated in the plots.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6) Classification
    """)
    return


@app.cell(hide_code=True)
def _(mo, n_inner_folds, sessions):
    _n = len(sessions)
    _inner_now = (
        f"With {_n} sessions, each outer fold has {_n - 1} training sessions, so the inner "
        "loop is a leave-one-session-out."
        if _n >= 3
        else f"With {_n} sessions, each outer fold has a single training session, so the inner "
        f"folds are the {n_inner_folds} time blocks."
    )
    mo.md(rf"""
    ### 6.0 Leave-one-session-out (LOSO) evaluation

    Each activity was recorded in several independent **sessions** (here {_n}:
    {", ".join(f"s{_s}" for _s in sessions)}). To measure how well a model generalises to a
    **new recording**, the evaluation is a **leave-one-session-out** cross-validation:

    - **Outer loop (evaluation):** each session is held out in turn as the test set, and the model
      is trained on the other session(s). This gives {_n} folds. The reported **LOSO score** is
      the mean (± std) over the held-out sessions, and the confusion matrix pools the predictions
      of every held-out session.
    - **Inner loop (hyper-parameter tuning):** inside each outer fold, hyper-parameters are chosen
      on the training sessions only. With several training sessions, one training session is held
      out at a time (inner LOSO). With a single training session, the inner folds are
      {n_inner_folds} contiguous blocks in time of each recording, and training windows that
      overlap the validation block are purged. {_inner_now}

    The held-out session is never used for any choice, only for the evaluation.
    """)
    return


@app.cell(hide_code=True)
def _(labels, mo):
    _k = len(labels)
    mo.md(rf"""
    ### 6.1 Metrics: MCC and macro F1

    With {_k} activities of unequal size, the **accuracy** is hard to read: a random guess is
    already right for about 1/{_k} of the windows, and a model that ignores a small activity
    barely loses any accuracy. Two other scores are used instead.

    | | Macro F1 | Matthews correlation coefficient (MCC) |
    |---|---|---|
    | **What it is** | F1 (balance of precision and recall) of each class, averaged with every class counting the same | One correlation between the true and the predicted classes, computed from the whole confusion matrix |
    | **Range** | 0 to 1 | −1 to 1 (1 = perfect, 0 = chance, < 0 = worse than chance) |
    | **Chance level** | Depends on the number of classes (about 1/{_k} for {_k} classes) | Always 0 |
    | **Class weight** | Every class counts the same, whatever its number of windows | Classes count roughly by their number of windows, but always predicting the largest class still scores 0 |
    | **Per class** | Yes: the F1 of each class shows which one drags it down | No: a single number |

    - The **MCC is the main score**: the hyper-parameters are selected on it, and the best model
      is the one with the highest MCC. Because its chance level is always 0, it can be compared
      between the {_k} activities and the coarser activity groups (section 7.1).
    - The **macro F1** checks that no activity is neglected. An MCC clearly above the macro F1
      means that the errors are concentrated on a few activities, which count for more in the
      macro F1 than in the MCC.
    - An MCC of 0.6 is a correlation, not "60 % correct".

    The random baseline (section 6.2) gives the chance level of both scores on the held-out
    sessions.
    """)
    return


@app.cell
def _(
    data_output,
    data_position,
    data_session,
    duration_seconds,
    np,
    overlap_seconds,
    sessions,
):
    n_inner_folds = 5

    _step_seconds = duration_seconds - overlap_seconds
    gap_windows = (
        int(np.ceil(overlap_seconds / _step_seconds))
        if overlap_seconds > 0
        else 0
    )

    def inner_cv(train_idx):
        """(train, validation) folds for hyper-parameter tuning, as positions inside `train_idx`."""
        _sess = data_session[train_idx]
        _train_sessions = np.unique(_sess)
        if len(_train_sessions) >= 2:
            # Leave one training session out
            return [
                (np.flatnonzero(_sess != _s), np.flatnonzero(_sess == _s))
                for _s in _train_sessions
            ]
        # A single training session (one recording per activity): contiguous blocks in time,
        # purging the training windows that overlap the validation block.
        _y = data_output[train_idx]
        _pos = data_position[train_idx]
        _groups = np.empty(len(train_idx), dtype=int)
        for _cls in np.unique(_y):
            _m = _y == _cls
            _groups[_m] = _pos[_m] * n_inner_folds // (_pos[_m].max() + 1)
        _folds = []
        for _k in range(n_inner_folds):
            _val = _groups == _k
            _keep = ~_val
            for _cls in np.unique(_y):
                _cls_val = _pos[_val & (_y == _cls)]
                if len(_cls_val) == 0:
                    continue
                _keep &= ~(
                    (_y == _cls)
                    & (_pos >= _cls_val.min() - gap_windows)
                    & (_pos <= _cls_val.max() + gap_windows)
                )
            _folds.append((np.flatnonzero(_keep), np.flatnonzero(_val)))
        return _folds

    if len(sessions) < 2:
        raise ValueError("Leave-one-session-out needs at least two sessions.")

    outer_folds = []
    for _s in sessions:
        _test = np.flatnonzero(data_session == _s)
        _train = np.flatnonzero(data_session != _s)
        _inner = inner_cv(_train)
        outer_folds.append(
            {"session": _s, "train": _train, "test": _test, "inner_cv": _inner}
        )
        print(
            f"Test session {_s}: train {len(_train)} windows (sessions "
            f"{sorted(set(data_session[_train]))}) | test {len(_test)} windows | "
            f"{len(_inner)} inner folds"
        )
    return n_inner_folds, outer_folds


@app.cell
def _(
    GridSearchCV,
    data_input,
    data_output,
    f1_score,
    matthews_corrcoef,
    np,
    outer_folds,
    plt,
):
    def _short(key):
        return key.split("__")[-1]

    def plot_search(name, search, x_param=None):
        """CV MCC (± std) vs one hyper-parameter, one line per combination of the others."""
        res = search.cv_results_
        keys = list(res["params"][0].keys())
        x_param = x_param or keys[0]
        others = [k for k in keys if k != x_param]

        # Hyper-parameter values can be None or tuples -> use categorical x positions
        x_values = list(dict.fromkeys(p[x_param] for p in res["params"]))
        x_pos = {v: i for i, v in enumerate(x_values)}

        lines = {}
        for i, p in enumerate(res["params"]):
            lines.setdefault(tuple(p[k] for k in others), []).append(i)

        # Lines often have identical scores (e.g. max_depth=10/20/None) -> shift each line
        # slightly along x and give it its own colour, marker and line style so all stay visible.
        n_lines = len(lines)
        width = min(0.3, 0.06 * (n_lines - 1)) if n_lines > 1 else 0.0
        offsets = [
            (j / (n_lines - 1) - 0.5) * width if n_lines > 1 else 0.0
            for j in range(n_lines)
        ]
        colors = (
            plt.cm.tab10(range(n_lines))
            if n_lines <= 10
            else plt.cm.viridis(np.linspace(0, 1, n_lines))
        )
        markers = ["o", "s", "^", "D", "v", "P", "X", "<", ">", "h"]
        linestyles = ["-", "--", "-.", ":"]

        fig, ax = plt.subplots(figsize=(12, 4.5))
        best = search.best_index_
        best_xy = None
        for j, (combo, idx) in enumerate(lines.items()):
            idx = sorted(idx, key=lambda i: x_pos[res["params"][i][x_param]])
            xs = (
                np.array([x_pos[res["params"][i][x_param]] for i in idx])
                + offsets[j]
            )
            label = (
                ", ".join(f"{_short(k)}={v}" for k, v in zip(others, combo))
                or name
            )
            ax.errorbar(
                xs,
                res["mean_test_score"][idx],
                yerr=res["std_test_score"][idx],
                color=colors[j],
                marker=markers[j % len(markers)],
                linestyle=linestyles[j % len(linestyles)],
                linewidth=1.8,
                markersize=6,
                capsize=3,
                elinewidth=1,
                label=label,
            )
            if best in idx:
                best_xy = (xs[idx.index(best)], res["mean_test_score"][best])

        ax.plot(
            *best_xy,
            marker="*",
            markersize=20,
            color="red",
            markeredgecolor="black",
            linestyle="none",
            zorder=5,
            label="best: "
            + ", ".join(
                f"{_short(k)}={v}" for k, v in search.best_params_.items()
            ),
        )
        ax.set_xticks(range(len(x_values)))
        ax.set_xticklabels([str(v) for v in x_values])
        ax.set_xlabel(_short(x_param))
        ax.set_ylabel("Inner CV MCC (training sessions)")
        ax.set_title(f"{name}: cross-validated MCC vs {_short(x_param)}")
        ax.grid(True)
        ax.legend(fontsize="small", loc="upper left", bbox_to_anchor=(1.01, 1))
        plt.tight_layout()
        plt.show()
        plt.close(
            fig
        )  # avoid marimo displaying the still-open figure a second time
        return fig

    def tune_and_evaluate(name, estimator, param_grid, x_param=None):
        """Leave-one-session-out evaluation with nested hyper-parameter tuning.

        For each held-out session: grid search on the other sessions (inner CV), refit on all of
        them, then evaluate on the held-out session. Also plots the inner CV MCC vs
        `x_param` (default: the first hyper-parameter of the grid) for every outer fold.
        """
        folds, y_true_all, y_pred_all = [], [], []
        for fold in outer_folds:
            X_tr, y_tr = data_input[fold["train"]], data_output[fold["train"]]
            X_te, y_te = data_input[fold["test"]], data_output[fold["test"]]
            search = GridSearchCV(
                estimator,
                param_grid,
                cv=fold["inner_cv"],
                scoring="matthews_corrcoef",
                n_jobs=-1,
            )
            search.fit(X_tr, y_tr)
            y_pred = search.predict(X_te)
            folds.append(
                {
                    "session": fold["session"],
                    "figure": plot_search(
                        f"{name} (test session {fold['session']})",
                        search,
                        x_param,
                    ),
                    "search": search,
                    "best_params": search.best_params_,
                    "inner_cv_mcc": search.best_score_,
                    "inner_cv_std": search.cv_results_["std_test_score"][
                        search.best_index_
                    ],
                    "test_mcc": matthews_corrcoef(y_te, y_pred),
                    "test_macro_f1": f1_score(y_te, y_pred, average="macro"),
                    "y_true": y_te,
                    "y_pred": y_pred,
                }
            )
            y_true_all.append(y_te)
            y_pred_all.append(y_pred)

        _mcc = np.array([f["test_mcc"] for f in folds])
        _f1 = np.array([f["test_macro_f1"] for f in folds])
        return {
            "model": name,
            "folds": folds,
            "loso_mcc": _mcc.mean(),
            "loso_std": _mcc.std(),
            "loso_macro_f1": _f1.mean(),
            "y_true": np.concatenate(y_true_all),
            "y_pred": np.concatenate(y_pred_all),
        }

    def print_result(result):
        for f in result["folds"]:
            if "best_params" in f:
                _params = ", ".join(
                    f"{_short(k)}={v}" for k, v in f["best_params"].items()
                )
                print(f"Test session {f['session']}: {_params}")
        print(
            f"LOSO MCC: {result['loso_mcc']:.3f} ± {result['loso_std']:.3f} "
            f"| macro F1: {result['loso_macro_f1']:.3f}"
        )

    return print_result, tune_and_evaluate


@app.cell(hide_code=True)
def _(label_dict, mo):
    mo.md(rf"""
    ### 6.2 Naive baseline: random guess

    The baseline ignores the features and predicts, for every window, one of the
    {len(label_dict)} activities chosen **uniformly at random**. It needs no training and gives the
    chance level of each score on the same held-out sessions as the models. Its scores are averaged
    over many random draws so that they do not depend on one particular draw. A model is only
    useful if it is clearly above this baseline.
    """)
    return


@app.cell
def _(f1_score, matthews_corrcoef, np):
    n_random_draws = 500

    def random_scores(y_true, classes, n_draws=n_random_draws, seed=0):
        """Mean MCC and macro F1 of a uniform random guess among `classes` over `n_draws` draws."""
        _rng = np.random.default_rng(seed)
        _classes = np.asarray(classes)
        _mcc, _f1 = [], []
        for _ in range(n_draws):
            _pred = _classes[_rng.integers(len(_classes), size=len(y_true))]
            _mcc.append(matthews_corrcoef(y_true, _pred))
            _f1.append(
                f1_score(
                    y_true,
                    _pred,
                    labels=_classes,
                    average="macro",
                    zero_division=0,
                )
            )
        return float(np.mean(_mcc)), float(np.mean(_f1))

    return (random_scores,)


@app.cell
def _(data_output, label_dict, np, outer_folds, print_result, random_scores):
    _folds = []
    for _fold in outer_folds:
        _mcc, _f1 = random_scores(
            data_output[_fold["test"]], sorted(label_dict)
        )
        _folds.append(
            {
                "session": _fold["session"],
                "test_mcc": _mcc,
                "test_macro_f1": _f1,
            }
        )
    _mccs = np.array([_f["test_mcc"] for _f in _folds])
    baseline_result = {
        "model": "Random baseline",
        "folds": _folds,
        "loso_mcc": _mccs.mean(),
        "loso_std": _mccs.std(),
        "loso_macro_f1": np.mean([_f["test_macro_f1"] for _f in _folds]),
    }
    print_result(baseline_result)
    return (baseline_result,)


@app.cell(hide_code=True)
def _(knn_k_values, mo):
    mo.md(rf"""
    ### 6.3 K-Nearest Neighbours (KNN)

    KNN predicts the majority class among the K nearest training points. With K = 1 a new point
    simply takes the class of its closest neighbour (low bias, high variance). With K = number of
    data points − 1 it always predicts the overall majority class. K therefore controls the
    bias/variance trade-off, and values from {min(knn_k_values)} to {max(knn_k_values)} are compared with cross-validation.

    Choosing K (or any hyper-parameter) because it gives the best score on the whole dataset or on
    the test set would be a form of data leakage and give an optimistic score. K is therefore
    selected with the inner cross-validation on the training sessions only, and the held-out
    session is used once at the end of each LOSO fold.
    """)
    return


@app.cell
def _():
    knn_k_values = list(range(1, 31))
    return (knn_k_values,)


@app.cell
def _(
    KNeighborsClassifier,
    StandardScaler,
    knn_k_values,
    make_pipeline,
    print_result,
    tune_and_evaluate,
):
    knn_result = tune_and_evaluate(
        "KNN",
        make_pipeline(StandardScaler(), KNeighborsClassifier()),
        {"kneighborsclassifier__n_neighbors": knn_k_values},
    )
    print_result(knn_result)
    return (knn_result,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 6.4 Random Forest
    """)
    return


@app.cell
def _(RandomForestClassifier, print_result, tune_and_evaluate):
    rf_result = tune_and_evaluate(
        "Random Forest",
        RandomForestClassifier(random_state=0),
        {"n_estimators": [50, 100, 200, 400], "max_depth": [None, 5, 10, 20]},
        x_param="n_estimators",
    )
    print_result(rf_result)
    return (rf_result,)


@app.cell
def _(feature_names, np, plt, recordings, rf_result):
    # Replace the generic "chN" suffix with the actual channel name
    _channels = [
        c.split(" (")[0] for c in next(iter(recordings.values())).columns
    ]
    pretty_feature_names = np.array(
        [
            n.rsplit("_ch", 1)[0]
            + " | "
            + _channels[int(n.rsplit("_ch", 1)[1])]
            for n in feature_names
        ]
    )

    # Mean over the models trained in each LOSO fold
    rf_importances = np.mean(
        [
            _f["search"].best_estimator_.feature_importances_
            for _f in rf_result["folds"]
        ],
        axis=0,
    )
    _top = np.argsort(rf_importances)[::-1][:20]

    _fig, _ax = plt.subplots(figsize=(10, 7))
    _ax.barh(pretty_feature_names[_top][::-1], rf_importances[_top][::-1])
    _ax.set_xlabel("Mean decrease in impurity")
    _ax.set_title(
        "Random Forest: top 20 feature importances (mean over LOSO folds)"
    )
    _ax.grid(True, axis="x")
    plt.tight_layout()
    _fig
    return pretty_feature_names, rf_importances


@app.cell(hide_code=True)
def _(feature_names, mo, np, pretty_feature_names, rf_importances):
    _order = np.argsort(rf_importances)[::-1]
    _families = np.array([n.rsplit("_ch", 1)[0] for n in feature_names])
    _dom_rank = 1 + next(
        r for r, i in enumerate(_order) if _families[i] == "dominant_freq"
    )
    _family_share = {
        fam: rf_importances[_families == fam].sum() / rf_importances.sum()
        for fam in dict.fromkeys(_families)
    }
    _top_family = max(_family_share, key=_family_share.get)
    _top5 = ", ".join(f"*{pretty_feature_names[i]}*" for i in _order[:5])
    mo.md(
        "The dominant frequency, initially expected to be the most discriminative feature, is "
        f"ranked **{_dom_rank}** out of {len(feature_names)} (best channel: "
        f"*{pretty_feature_names[_order[_dom_rank - 1]]}*). The five most important features are "
        f"{_top5}. Summed over the channels, the feature with the largest share of the importance "
        f"is **{_top_family}** ({100 * _family_share[_top_family]:.0f} % of the total)."
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 6.5 Artificial Neural Network (MLP)
    """)
    return


@app.cell
def _(
    MLPClassifier,
    StandardScaler,
    make_pipeline,
    print_result,
    tune_and_evaluate,
):
    ann_result = tune_and_evaluate(
        "ANN (MLP)",
        # max_iter is high enough for the optimizer to converge on every configuration
        make_pipeline(
            StandardScaler(), MLPClassifier(max_iter=5000, random_state=0)
        ),
        {
            "mlpclassifier__hidden_layer_sizes": [
                (16,),
                (32,),
                (64,),
                (32, 16),
                (64, 32),
            ],
            "mlpclassifier__alpha": [1e-4, 1e-2, 1e-1],
        },
        x_param="mlpclassifier__hidden_layer_sizes",
    )
    print_result(ann_result)
    return (ann_result,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7) Evaluation and comparison
    """)
    return


@app.cell
def _(ann_result, baseline_result, knn_result, label_dict, mo, rf_result):
    model_results = [knn_result, rf_result, ann_result]

    def _fmt_params(params):
        return ", ".join(
            f"`{k.split('__')[-1]}={v}`" for k, v in params.items()
        )

    def _fold_params(r):
        if r is baseline_result:
            return f"uniform random guess among {len(label_dict)} activities"
        return "<br>".join(
            f"s{f['session']}: {_fmt_params(f['best_params'])}"
            for f in r["folds"]
        )

    _rows = "\n".join(
        f"| {r['model']} | {_fold_params(r)} "
        f"| {r['loso_mcc']:.3f} ± {r['loso_std']:.3f} | {r['loso_macro_f1']:.3f} |"
        for r in [baseline_result] + model_results
    )
    best_result = max(model_results, key=lambda r: r["loso_mcc"])

    comparison_table = (
        "| Model | Best hyper-parameters (per test session) "
        "| LOSO MCC | LOSO macro F1 |\n"
        "|---|---|---|---|\n"
        f"{_rows}\n\n"
        f"Best model (highest LOSO MCC): **{best_result['model']}**, against an MCC of "
        f"{baseline_result['loso_mcc']:.3f} and a macro F1 of "
        f"{baseline_result['loso_macro_f1']:.3f} for the random baseline."
    )
    mo.md(comparison_table)
    return best_result, model_results


@app.cell
def _(
    ConfusionMatrixDisplay,
    best_result,
    classification_report,
    confusion_matrix,
    label_dict,
    plt,
):
    y_true = best_result["y_true"]
    _class_names = [label_dict[i] for i in sorted(label_dict)]
    _cm = confusion_matrix(
        y_true, best_result["y_pred"], labels=sorted(label_dict)
    )
    _fig, _ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(_cm, display_labels=_class_names).plot(
        ax=_ax, xticks_rotation=45, colorbar=False
    )
    _ax.set_title(
        f"Confusion matrix, all held-out sessions (LOSO) — {best_result['model']}"
    )
    plt.tight_layout()
    print(
        classification_report(
            y_true,
            best_result["y_pred"],
            labels=sorted(label_dict),
            target_names=_class_names,
            zero_division=0,
        )
    )
    _fig
    return


@app.cell(hide_code=True)
def _(best_result, confusion_matrix, label_dict, mo, np):
    _cm = confusion_matrix(
        best_result["y_true"], best_result["y_pred"], labels=sorted(label_dict)
    )
    _recall = np.diag(_cm) / _cm.sum(axis=1)
    _off = _cm.copy()
    np.fill_diagonal(_off, 0)
    _lines = []
    for _i in np.argsort(_recall)[::-1]:
        _line = f"- **{label_dict[_i]}**: recall {_recall[_i]:.2f}"
        if _off[_i].sum() > 0:
            _j = int(np.argmax(_off[_i]))
            _line += f", most often mistaken for *{label_dict[_j]}* ({_off[_i, _j]} windows)"
        _lines.append(_line)
    mo.md(
        "The best model is the one with the highest LOSO MCC, i.e. the best MCC on "
        f"sessions it was not trained on (**{best_result['model']}**, "
        f"{best_result['loso_mcc']:.3f}). The confusion matrix pools its predictions on every "
        "held-out session. Recall per activity:\n\n"
        + "\n".join(_lines)
        + "\n\nChoosing the best of several models on the LOSO score makes that one score "
        "slightly optimistic, and with few sessions this choice is uncertain."
    )
    return


@app.cell
def _():
    # Coarser categories: each activity is mapped to a group of similar activities.
    # Activities that are not listed here keep their own name as group.
    activity_groups = {
        "violin": "arm movement",
        "hammer": "arm movement",
        "subway": "passive transport",
        "elevator": "passive transport",
        "running": "locomotion",
        "side_steps": "locomotion",
    }
    return (activity_groups,)


@app.cell(hide_code=True)
def _(activity_groups, best_result, labels, mo):
    _members = {}
    for _a in labels:
        _members.setdefault(activity_groups.get(_a, _a), []).append(_a)
    _absent = [_a for _a in activity_groups if _a not in labels]
    _lines = "\n".join(
        f"- **{_g}**: {', '.join(_m)}" for _g, _m in _members.items()
    )
    _absent_note = (
        f"\n\nNot evaluated (no recording in every session): {', '.join(_absent)}."
        if _absent
        else ""
    )
    mo.md(
        "### 7.1 Evaluation by activity group\n\n"
        "The activities are grouped into families of similar movements. The best model "
        f"(**{best_result['model']}**) is **not retrained**: its LOSO predictions are reused and "
        "both the true and the predicted activity are replaced by their group. The scores below "
        "therefore show how well the model recognises the *kind* of activity, and which of its "
        "errors are confusions inside a group. The random baseline is computed again at the group "
        f"level: a uniform random guess among the {len(_members)} groups.\n\n"
        f"{_lines}{_absent_note}"
    )
    return


@app.cell
def _(
    activity_groups,
    baseline_result,
    best_result,
    f1_score,
    label_dict,
    matthews_corrcoef,
    np,
    random_scores,
):
    # Group of each class index, and the list of groups in the order of `activity_groups`
    group_of_class = np.array(
        [
            activity_groups.get(label_dict[_i], label_dict[_i])
            for _i in sorted(label_dict)
        ]
    )
    group_names = [
        _g
        for _g in dict.fromkeys(
            list(activity_groups.values()) + list(group_of_class)
        )
        if _g in set(group_of_class)
    ]

    group_folds = []
    for _f, _b in zip(best_result["folds"], baseline_result["folds"]):
        _gt, _gp = group_of_class[_f["y_true"]], group_of_class[_f["y_pred"]]
        _rand_mcc, _rand_f1 = random_scores(_gt, group_names)
        group_folds.append(
            {
                "session": _f["session"],
                "activity_mcc": _f["test_mcc"],
                "activity_macro_f1": _f["test_macro_f1"],
                "activity_random_mcc": _b["test_mcc"],
                "activity_random_macro_f1": _b["test_macro_f1"],
                "group_mcc": matthews_corrcoef(_gt, _gp),
                "group_macro_f1": f1_score(
                    _gt, _gp, labels=group_names, average="macro"
                ),
                "group_random_mcc": _rand_mcc,
                "group_random_macro_f1": _rand_f1,
            }
        )
    group_true = group_of_class[best_result["y_true"]]
    group_pred = group_of_class[best_result["y_pred"]]

    def _mean(key):
        return np.mean([_r[key] for _r in group_folds])

    print(
        f"LOSO group MCC: {_mean('group_mcc'):.3f} "
        f"± {np.std([_r['group_mcc'] for _r in group_folds]):.3f} "
        f"| macro F1: {_mean('group_macro_f1'):.3f}"
    )
    print(
        f"Random baseline (groups): MCC {abs(_mean('group_random_mcc')):.3f} "
        f"| macro F1: {_mean('group_random_macro_f1'):.3f}"
    )
    return group_folds, group_names, group_of_class, group_pred, group_true


@app.cell
def _(best_result, group_folds, group_names, label_dict, np, plt):
    # Activity level vs group level: LOSO mean ± std, with the random baseline of each level
    _levels = [
        ("activity", f"Activities ({len(label_dict)} classes)", "tab:gray"),
        ("group", f"Groups ({len(group_names)} classes)", "tab:blue"),
    ]
    _metrics = [("mcc", "MCC"), ("macro_f1", "Macro F1")]

    _fig, _axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    _x = np.arange(len(_levels))
    for _ax, (_m, _title) in zip(_axes, _metrics):
        _vals = [
            [_r[f"{_lvl}_{_m}"] for _r in group_folds]
            for _lvl, _, _ in _levels
        ]
        _bars = _ax.bar(
            _x,
            [np.mean(_v) for _v in _vals],
            0.6,
            yerr=[np.std(_v) for _v in _vals],
            capsize=4,
            color=[_c for _, _, _c in _levels],
        )
        _ax.bar_label(_bars, fmt="%.2f", fontsize=9, padding=2)
        _ax.hlines(
            [
                np.mean([_r[f"{_lvl}_random_{_m}"] for _r in group_folds])
                for _lvl, _, _ in _levels
            ],
            _x - 0.35,
            _x + 0.35,
            colors="black",
            linestyles="--",
            linewidth=1.5,
            label="Random baseline",
        )
        _ax.set_xticks(_x)
        _ax.set_xticklabels([_name for _, _name, _ in _levels])
        _ax.set_title(_title)
        _ax.grid(True, axis="y", alpha=0.4)
    _axes[0].set_ylim(-0.05, 1.1)
    _axes[0].set_ylabel("LOSO score (mean ± std over held-out sessions)")
    _axes[0].legend(loc="upper left", fontsize="small")
    _fig.suptitle(
        f"{best_result['model']}: activity level vs group level (LOSO)"
    )
    plt.tight_layout()
    _fig
    return


@app.cell
def _(
    ConfusionMatrixDisplay,
    best_result,
    classification_report,
    confusion_matrix,
    group_names,
    group_pred,
    group_true,
    np,
    plt,
):
    from sklearn.metrics import precision_recall_fscore_support

    _prec, _rec, _f1, _support = precision_recall_fscore_support(
        group_true, group_pred, labels=group_names, zero_division=0
    )

    _fig, (_ax_m, _ax_cm) = plt.subplots(
        1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.2, 1]}
    )
    # Precision / recall / F1 per group (pooled over the held-out sessions)
    _x = np.arange(len(group_names))
    _w = 0.27
    for _k, (_vals, _name, _color) in enumerate(
        [
            (_prec, "Precision", "tab:blue"),
            (_rec, "Recall", "tab:orange"),
            (_f1, "F1", "tab:green"),
        ]
    ):
        _bars = _ax_m.bar(
            _x + (_k - 1) * _w, _vals, _w, label=_name, color=_color
        )
        _ax_m.bar_label(_bars, fmt="%.2f", fontsize=8, padding=2)
    _ax_m.set_xticks(_x)
    _ax_m.set_xticklabels(
        [f"{_g}\n({_n} windows)" for _g, _n in zip(group_names, _support)]
    )
    _ax_m.set_ylim(0, 1.08)
    _ax_m.set_ylabel("Score (all held-out sessions)")
    _ax_m.set_title("Metrics per group")
    _ax_m.grid(True, axis="y", alpha=0.4)
    _ax_m.legend(loc="lower left", fontsize="small")

    _cm = confusion_matrix(group_true, group_pred, labels=group_names)
    ConfusionMatrixDisplay(_cm, display_labels=group_names).plot(
        ax=_ax_cm, xticks_rotation=20, colorbar=False
    )
    _ax_cm.set_title("Confusion matrix by group")
    _fig.suptitle(
        f"{best_result['model']}, predictions on all held-out sessions (LOSO)"
    )
    plt.tight_layout()
    print(
        classification_report(
            group_true,
            group_pred,
            labels=group_names,
            zero_division=0,
        )
    )
    _fig
    return


@app.cell(hide_code=True)
def _(best_result, group_folds, group_names, group_of_class, mo, np):
    _y_true, _y_pred = best_result["y_true"], best_result["y_pred"]
    _errors = _y_true != _y_pred
    _within = _errors & (group_of_class[_y_true] == group_of_class[_y_pred])
    _share_within = _within.sum() / max(_errors.sum(), 1)

    def _mean(key):
        # round then add 0.0 so that a tiny negative value is not shown as -0.000
        return round(float(np.mean([_r[key] for _r in group_folds])), 3) + 0.0

    mo.md(
        f"At the group level, the LOSO MCC is **{_mean('group_mcc'):.3f}** (macro F1 "
        f"{_mean('group_macro_f1'):.3f}), against {_mean('activity_mcc'):.3f} (macro F1 "
        f"{_mean('activity_macro_f1'):.3f}) at the activity level. Of the "
        f"{_errors.sum()} activity-level errors, **{_within.sum()} ({100 * _share_within:.0f} %)** "
        "are confusions between two activities of the same group.\n\n"
        "The group task is easier: with fewer classes, a random guess is already right more "
        f"often (1/{len(group_names)} instead of 1/{len(group_of_class)}). The macro F1 of the "
        f"random baseline reflects this ({_mean('group_random_macro_f1'):.3f} for the groups vs "
        f"{_mean('activity_random_macro_f1'):.3f} for the activities), whereas its MCC stays close "
        f"to 0 at both levels ({_mean('group_random_mcc'):.3f} and "
        f"{_mean('activity_random_mcc'):.3f}): the MCC already corrects for chance, which makes the "
        "two levels easier to compare. The activity-level LOSO result stays the main measure of the "
        "model, while the group view shows *where* its errors are."
    )
    return


@app.cell(hide_code=True)
def _(baseline_result, label_dict, mo, model_results, np):
    _qualitative = {
        "KNN": ("Easy to interpret", "Very low"),
        "Random Forest": ("Good (feature importances)", "Medium"),
        "ANN (MLP)": ("Hard", "High"),
        "Random baseline": ("-", "None"),
    }
    _header = (
        "| Model | LOSO MCC | LOSO macro F1 | Interpretability | Cost |\n"
        "|---|---|---|---|---|"
    )
    _rows = "\n".join(
        f"| {r['model']} "
        + f"| {r['loso_mcc']:.3f} ± {r['loso_std']:.3f} | {r['loso_macro_f1']:.3f} | "
        + " | ".join(_qualitative.get(r["model"], ("", "")))
        + " |"
        for r in [baseline_result] + model_results
    )

    # Ranking and whether the lead is larger than the session-to-session spread
    _ranked = sorted(model_results, key=lambda r: r["loso_mcc"], reverse=True)
    _best, _second = _ranked[0], _ranked[1]
    _gap = _best["loso_mcc"] - _second["loso_mcc"]
    _spread = max(_best["loso_std"], _second["loso_std"])
    _verdict = (
        f"**{_best['model']}** has the highest LOSO MCC, but its lead over "
        f"{_second['model']} ({_gap:.3f}) is smaller than the spread between held-out sessions "
        f"(± {_spread:.3f}): with this data, no model is clearly better than the others."
        if _gap < _spread
        else f"**{_best['model']}** has the highest LOSO MCC, ahead of "
        f"{_second['model']} by {_gap:.3f}, more than the spread between held-out sessions "
        f"(± {_spread:.3f})."
    )

    # Balance between activities: macro F1 and the worst recognised activity of each model
    _best_f1_r = max(model_results, key=lambda r: r["loso_macro_f1"])

    def _worst_recall(r):
        _rec = {
            label_dict[_c]: np.mean(r["y_pred"][r["y_true"] == _c] == _c)
            for _c in sorted(label_dict)
        }
        _a = min(_rec, key=_rec.get)
        return _a, _rec[_a]

    _worst = [_worst_recall(r) for r in model_results]
    _worst_names = {_a for _a, _ in _worst}
    _worst_text = (
        f"every model fails on **{_worst[0][0]}** (recall "
        + ", ".join(
            f"{r['model']} {_v:.2f}"
            for r, (_, _v) in zip(model_results, _worst)
        )
        + "), so this is a limit of the data rather than of one classifier"
        if len(_worst_names) == 1
        else "worst recognised activity of each model: "
        + ", ".join(
            f"{r['model']}: {_a} ({_v:.2f})"
            for r, (_a, _v) in zip(model_results, _worst)
        )
    )

    # Stability across held-out sessions
    _unstable = max(model_results, key=lambda r: r["loso_std"])

    # Hyper-parameters chosen in each fold for KNN
    _knn = next((r for r in model_results if r["model"] == "KNN"), None)
    _knn_note = ""
    if _knn is not None:
        _ks = [
            f["best_params"]["kneighborsclassifier__n_neighbors"]
            for f in _knn["folds"]
        ]
        _knn_note = (
            f" KNN selects K = {_ks[0]} in every fold"
            if len(set(_ks)) == 1
            else f" KNN selects K = {', '.join(map(str, _ks))} in the {len(_ks)} folds"
        ) + (
            ": a new window simply takes the class of its closest training window, so the "
            "model reproduces the training session closely rather than learning a smooth "
            "boundary."
            if max(_ks) == 1
            else "."
        )

    _mccs = [r["loso_mcc"] for r in model_results]
    mo.md(
        "## 8) Discussion\n\n"
        "### 8.1 Comparison of the classifiers\n\n"
        "LOSO scores: mean ± std over the held-out sessions.\n\n"
        f"{_header}\n{_rows}\n\n"
        f"- **Against chance.** The random baseline has an MCC of "
        f"{baseline_result['loso_mcc']:.3f} and a macro F1 of "
        f"{baseline_result['loso_macro_f1']:.3f}. Every model is above it "
        f"(lowest LOSO MCC {min(_mccs):.3f}), so the features carry real information about the "
        "activity.\n"
        f"- **Ranking.** LOSO MCCs range from {min(_mccs):.3f} to {max(_mccs):.3f}. "
        f"{_verdict}\n"
        f"- **Balance between activities.** {_best_f1_r['model']} has the highest macro F1 "
        f"({_best_f1_r['loso_macro_f1']:.3f}). Over all held-out sessions, {_worst_text}.\n"
        f"- **Stability.** {_unstable['model']} varies the most between held-out sessions "
        f"(± {_unstable['loso_std']:.3f}), so its result depends the most on which session it is "
        f"trained on.{_knn_note}"
    )
    return


@app.cell(hide_code=True)
def _(
    best_result,
    group_folds,
    group_names,
    group_of_class,
    group_pred,
    group_true,
    label_dict,
    mo,
    np,
):
    _y_true, _y_pred = best_result["y_true"], best_result["y_pred"]
    _errors = _y_true != _y_pred
    _within = _errors & (group_of_class[_y_true] == group_of_class[_y_pred])

    # Most frequent confusions (true activity -> predicted activity)
    _pairs = {}
    for _t, _p in zip(_y_true[_errors], _y_pred[_errors]):
        _pairs[(_t, _p)] = _pairs.get((_t, _p), 0) + 1
    _top = sorted(_pairs.items(), key=lambda kv: kv[1], reverse=True)[:3]
    _top_text = ", ".join(
        f"{label_dict[_t]} predicted as {label_dict[_p]} ({_n} windows)"
        for (_t, _p), _n in _top
    )

    # Recall per activity: best and worst recognised
    _recall = {
        label_dict[_c]: np.mean(_y_pred[_y_true == _c] == _c)
        for _c in sorted(label_dict)
    }
    _best_act = max(_recall, key=_recall.get)
    _worst_act = min(_recall, key=_recall.get)
    _g_mcc = np.mean([_r["group_mcc"] for _r in group_folds])

    # Recall per group and where the windows of the weakest group go
    _g_recall = {
        _g: np.mean(group_pred[group_true == _g] == _g) for _g in group_names
    }
    _reliable = [_g for _g in group_names if _g_recall[_g] >= 0.9]
    _weak = min(_g_recall, key=_g_recall.get)
    _weak_out = group_pred[(group_true == _weak) & (group_pred != _weak)]
    _weak_dest, _weak_n = np.unique(_weak_out, return_counts=True)
    _weak_to = _weak_dest[np.argmax(_weak_n)] if len(_weak_n) else None
    _group_text = (
        f"At the group level, {' and '.join(f'**{_g}** (recall {_g_recall[_g]:.2f})' for _g in _reliable)} "
        f"{'is' if len(_reliable) == 1 else 'are'} recognised reliably, but only "
        f"{100 * _g_recall[_weak]:.0f} % of the **{_weak}** windows are assigned to their group"
        + (
            f", and {_weak_n.max()} of them are predicted as *{_weak_to}*."
            if _weak_to is not None
            else "."
        )
        if _reliable and _g_recall[_weak] < 0.9
        else "Every group is recognised with a recall of at least 0.9."
    )

    mo.md(
        "### 8.2 Where the errors are\n\n"
        f"For the best model (**{best_result['model']}**), the most frequent confusions are: "
        f"{_top_text}. Over all held-out sessions, {_within.sum()} of its {_errors.sum()} errors "
        f"({100 * _within.sum() / max(_errors.sum(), 1):.0f} %) are between two activities of the "
        f"same group, and the group of the activity is recognised with an MCC of "
        f"{_g_mcc:.3f} (section 7.1).\n\n"
        f"{_group_text}\n\n"
        "Two different causes explain these errors:\n\n"
        "- **Similar activities.** Elevator and subway are both long periods of stillness with "
        "occasional accelerations. They share a single cluster in every projection of section 5, "
        "and the model confuses them in both directions.\n"
        "- **Differences between sessions.** Running and side steps are easy to tell apart within "
        "a session, but each activity forms a different island in each session (section 5). A "
        "model trained on one session meets windows in the other session that look unlike "
        "anything it learned. There is no shared locomotion cluster to fall back into, so it "
        "confuses the two activities and even sends many locomotion windows to another group. "
        "This is most likely due to the phone position or the way the movement was performed, "
        "not to the classifier.\n\n"
        f"The best recognised activity is **{_best_act}** (recall {_recall[_best_act]:.2f}), the "
        f"worst is **{_worst_act}** (recall {_recall[_worst_act]:.2f})."
    )
    return


@app.cell(hide_code=True)
def _(duration_seconds, features, mo, sessions, skipped_activities):
    _n = len(sessions)
    _missing_note = (
        "\n- **Missing activities.** Activities without a recording in every session "
        f"({', '.join(skipped_activities)}) cannot be evaluated with LOSO and are left out."
        if skipped_activities
        else ""
    )
    _counts = {_k: _F.shape[0] for _k, _F in features.items()}
    _smallest = min(_counts, key=_counts.get)
    _largest = max(_counts, key=_counts.get)
    _tuning_note = (
        "\n- **Hyper-parameter tuning.** With two sessions, each LOSO fold has a single training "
        "session, so the hyper-parameters are tuned on time blocks of that one recording. This "
        "favours settings that fit that recording closely, which may not be the best ones for a "
        "new session."
        if _n == 2
        else ""
    )
    mo.md(rf"""
    ### 8.3 Limitations

    - **Few sessions, one person.** The leave-one-session-out evaluation tests on whole
      recordings that were never seen during training, so it measures generalisation to a new
      session. With only {_n} sessions by the same person, it does not measure generalisation to
      other people, and the spread over folds (± std) rests on {_n} values only.
    - **Few and unbalanced windows.** With {duration_seconds} s windows, a recording gives
      between {_counts[_smallest]} windows ({_smallest[0]}, session {_smallest[1]}) and
      {_counts[_largest]} windows ({_largest[0]}, session {_largest[1]}). The activities with few
      windows weigh little in training, and an accuracy would hide the errors made on them. This
      is why the models are scored with the MCC and the macro F1, which both take every activity
      into account.{_tuning_note}{_missing_note}
    - **Phone placement.** The phone has to be in the same position and orientation for every
      recording, which is hard for some activities. A different placement changes the x, y and z
      channels even for the same movement. The session-specific islands of running and side
      steps (section 5) are probably a consequence of this, and they cause most of the errors
      outside the elevator/subway pair.
    - **Device.** The sampling frequency depends on the phone, and a recording made on a
      different phone can be recognised by the device rather than by the activity. All the
      recordings used here come from the same phone.
    - **Transitions.** The recordings contain noise at the start and end (placing and collecting
      the phone), which is only partly removed by trimming.
    """)
    return


@app.cell(hide_code=True)
def _(mo, skipped_activities):
    _record_missing = (
        f" (including session 1 of {', '.join(skipped_activities)})"
        if skipped_activities
        else ""
    )
    mo.md(rf"""
    ### 8.4 Possible improvements

    - **More data:** record more sessions per activity{_record_missing}, ideally by several
      people and with a written recording protocol (phone position, start and stop). With three
      or more sessions, the hyper-parameters can also be tuned with an inner leave-one-session-out.
    - **Balance the classes:** use class weights or the same number of windows per activity, so
      that the small activities weigh as much as the large ones during training.
    - **Orientation-robust features:** rely more on the absolute acceleration, or on features
      that do not change when the phone is rotated, to reduce the differences between sessions.
    - **Two-stage classification:** first predict the group of activities, then use a specialised
      model for each group (e.g. elevator vs subway) that can focus on the features that separate
      the two. This only helps once the locomotion group itself is recognised across sessions
      (section 7.1).
    """)
    return


if __name__ == "__main__":
    app.run()
